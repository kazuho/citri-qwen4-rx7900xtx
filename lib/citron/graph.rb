require_relative 'compute'
require_relative 'weights'
require_relative 'graph_prefill'

module Citron
  # Single-sequence text decode. Each instance records a consecutive group of layers.
  class Graph
    KERNELS = %w[decode attention_tile prepare].freeze

    # Layers whose K/V cache stays in system memory (Qwen4PromptGraph.groups
    # picks them when VRAM is short). CITRON_HOST_KV=3,7 picks them by hand,
    # CITRON_HOST_KV=none keeps every cache in VRAM.
    class << self
      attr_writer :host_kv_layers
      def host_kv_layers = @host_kv_layers ||= []

      def host_kv_setting
        value = ENV['CITRON_HOST_KV'] or return nil
        value.strip == 'none' ? [] : value.split(',').map { |i| Integer(i) }
      end

      # VRAM this process can allocate: the driver's device-local budget less
      # what other processes use, less CITRON_VRAM_MARGIN_MIB (default 256).
      def vram_limit
        budget, used = Compute.device_memory(nil)
        budget - used - Integer(ENV.fetch('CITRON_VRAM_MARGIN_MIB', '256')) * 1024**2
      end

      # Other device memory this process will allocate next to the target's
      # groups, by name: the DFlash2 drafter's arena, a vision projector.
      def extra_vram = @extra_vram ||= {}
    end
    attr_reader :input, :output, :position, :checkpoints, :ctx
    attr_writer :storage_bytes
    # Host K/V words of this group, and the VRAM copy shared by all groups.
    attr_reader :kv_words
    attr_accessor :kv_stage_words
    protected attr_reader :weights

    def initialize(model, layers, capacity, logits: false, greedy: false, batch: 1, owner: nil, start: 0)
      @model = model
      @owner, @region_start = owner, start
      @words = start
      # Experiment: CITRON_HOST_KV=3,7 keeps the K/V cache of every group that
      # contains one of these layers in system memory (binding 8).
      @kv_words = 0
      @host_kv = !(Graph.host_kv_layers & layers.to_a).empty?
      @batch = batch
      @strides = {}
      @temporary = {}
      @next_temporary = TEMP_BASE
      @partial_slots = {}
      @matrix_partials = {}
      @tables = File.binread(File.expand_path('../../build/iq-tables.bin', __dir__))
      @table_offset = reserve(@tables.bytesize / 4)
      @variants = {}
      @prompt_kernels = {}
      @quantized = {}
      @weights = @owner&.weights || {}
      @dispatches = []
      @placement_schedules = []
      @zero = []
      @kv_layout = []
      @checkpoints = {}
      @emb = meta('embedding_length')
      @eps = bits(meta('attention.layer_norm_rms_epsilon'))
      @capacity = capacity
      @position = alloc(1)
      @input = alloc(input_width)
      @output = layers.reduce(@input) { |x, layer| build_layer(x, layer) }
      @output_size = input_width
      if logits
        @output_size = model.tensors.fetch('output.weight').dims.last
        @layer = nil
        @output = output_projection(head_input(@output))
        select_output(greedy)
      end
      build_prompt_schedule if @batch > 1
      place_temporaries unless @temporary.empty?
    end

    def arena_bytes = @storage_bytes || @words * 4
    def resident_arena_bytes = @owner ? 0 : arena_bytes

    def resident_weight_bytes
      return 0 if @owner
      @weights.each_value.sum do |_,t,expand|
        weight_row_bytes(t,expand) * t.dims.drop(1).reduce(1, :*)
      end
    end

    attr_reader :zero

    def kv_bytes(tokens)
      @kv_layout.sum { |_,stride,ratio| (tokens/ratio)*stride*4 }
    end

    # RAM keeps one string per range. A file packs the ranges consecutively,
    # so a prefix restore must skip the unused suffix of each saved range.
    # A host K/V cache is copied directly instead of through the staging range.
    def transfer_kv(ctx, tokens, kv, stored_tokens, pos)
      file = kv.is_a?(File)
      @kv_layout.each do |offset,stride,ratio,host|
        n = (tokens/ratio)*stride*4
        data = file ? kv.fileno : kv[pos]
        result = if host
                   Compute.transfer_host_kv(ctx,offset*4,n,data,file ? pos : nil,!!stored_tokens)
                 else
                   Compute.transfer_kv(ctx,offset*4,@kv_scratch.first*4,@kv_scratch.last*4,n,
                                       data,file ? pos : nil,!!stored_tokens)
                 end
        kv << result unless file || stored_tokens
        pos += file ? ((stored_tokens || tokens)/ratio)*stride*4 : 1
      end
      pos
    end

    attr_accessor :workspace_bytes

    def shader_path(name)
      dir = workspace_bytes && name != 'qwen4_loop' ? 'workspace' : '.'
      File.expand_path("../../build/#{dir}/#{name}.spv", __dir__)
    end

    def run(resident: false, previous: nil, gpu_index: nil, readback: true, last_prompt_lane: nil, lifetime: nil)
      paths = [decode_shader, attention_shader, 'prepare'].map { |k| shader_path(k) }
      Compute.open(arena_bytes, paths.shift, parent: previous&.first, gpu_index: gpu_index, workspace_bytes: workspace_bytes || 0, lifetime: lifetime, upload: resident) do |ctx, arena|
        @ctx = ctx
        Compute.check(Compute.kv_buffer(ctx, @kv_words*4, (@kv_stage_words || 0)*4)) if @kv_words.positive?
        name = Compute.device_name(ctx).to_s
        masks = workspace_masks if workspace_bytes
        set_masks = ->(id) { Compute.workspace_masks(ctx,*masks.fetch(id,[0,0])) } if masks
        paths.each_with_index do |path,i|
          set_masks&.call(i+1)
          shader = File.binread(path)
          Compute.check(Compute.add_kernel(ctx, shader, shader.bytesize))
        end
        shader = File.binread(shader_path('tile_matvec'))
        @variants.each do |formats,id|
          set_masks&.call(id)
          Compute.check(Compute.public_send(variant_loader('tile_matvec'),ctx,shader,shader.bytesize,2,formats.pack('L2')))
        end
        unless @prompt_kernels.empty?
          binaries = {}
          @prompt_kernels.each do |(k,formats),id|
            set_masks&.call(id)
            code = binaries[k] ||= File.binread(shader_path(k))
            status = if formats
                       Compute.public_send(variant_loader(k),ctx,code,code.bytesize,2,formats.pack('L2'))
                     elsif %w[prompt_attention qwen4_delta_wave qwen4_scores_matrix qwen4_small_wmma qwen4_hc_wmma qwen4_dense_wmma qwen4_sparse_matrix qwen4_sparse_gated qwen4_iq4_matrix_prompt qwen4_q8_matrix_prompt].include?(k)
                       Compute.add_matrix_kernel(ctx, code, code.bytesize, 0)
                     else
                       Compute.add_kernel(ctx, code, code.bytesize)
                     end
            Compute.check(status)
          end
          arena[@prompt_base * 4, @prompt_params.bytesize] = @prompt_params if @prompt_params
        end
        upload_extra_parameters(arena)
        unless @owner
          File.open(@model.path, 'rb') do |io|
            @weights.each_value do |offset, t, expand|
              Weights.load(io, t, arena + offset * 4, expand, tile_words: weight_layout(t))
            end
          end
        end
        arena[@table_offset*4, @tables.bytesize] = @tables
        @zero.each { |offset, n| arena[offset * 4, n * 4] = "\0" * (n * 4) }
        if resident
          Compute.check(@owner ? Compute.upload_region(ctx,@owner.ctx,@region_start*4) : Compute.upload(ctx))
          ranges = [[@position,@batch]] + extra_inputs.map { |addr,n| [addr,n*@batch] }
          ranges << [@input,input_width*@batch] unless previous
          ranges << [@output,@output_size*@batch] if readback
          if lifetime && (entry = @kv_layout.find { |_,_,_,host| !host })
            # Transfers of arena K/V pass through a range of the arena's own cache.
            offset,stride, = entry
            @kv_scratch = [offset, [1024**2, @capacity*stride].min]
            ranges << @kv_scratch
          end
          arena = Compute::TransferArena.new(ctx,ranges + extra_transfer_ranges + (lifetime ? @zero : []))
          Compute.link(ctx, previous.first, @input * 4, previous.last * 4, input_width * 4) if previous
          inputs = [[@position * 4, 4]] + extra_inputs.map { |addr, words| [addr * 4, words * 4] }
          inputs.unshift([@input * 4, input_width * 4]) unless previous
          Compute.inputs(ctx, inputs)
        end
        record_input_transform(ctx,1)
        record_scalar_grids(ctx)
        record_aux_outputs(ctx,1) if resident
        Compute.output(ctx, @output * 4, @output_size * 4) if resident && readback
        Compute.check(Compute.finish(ctx))
        if @batch > 1
          Compute.check(Compute.begin_prompt(ctx))
          record_prompt_rows(ctx,previous,@batch,@prompt_dispatches)
          record_aux_outputs(ctx,@batch) if resident
          Compute.check(Compute.finish(ctx))
        end
        if last_prompt_lane
          Compute.check(Compute.begin_prompt(ctx))
          Compute.link(ctx, previous.first, @input * 4, (previous.last + last_prompt_lane * @emb) * 4, input_width * 4)
          record_scalar_grids(ctx)
          Compute.output(ctx, @output * 4, @output_size * 4)
          Compute.check(Compute.finish(ctx))
        end
        record_extra_schedules(ctx, previous, readback) if resident
        Compute.record_state_transfers(ctx, @zero) if lifetime
        yield ctx, arena, name
      end
    end

    def gpu_times(ctx)
      buf = "\0" * (8 * @dispatches.size)
      count = Compute.last_times(ctx, buf, @dispatches.size)
      sums = Hash.new(0.0)
      buf.unpack('d*').first(count).each_with_index do |ms, i|
        sums[dispatch_label(i)] += ms
      end
      sums
    end

    # [label, start ns, end ns] for each timed scalar dispatch of the last run.
    def gpu_ticks(ctx)
      buf = "\0" * (16 * @dispatches.size)
      count = Compute.last_ticks(ctx, buf, @dispatches.size)
      buf.unpack('d*').first(2*count).each_slice(2).each_with_index.map do |(start, finish), i|
        [dispatch_label(i), start, finish]
      end
    end

    def dispatch_label(i)
      kernel, _, params = @dispatches[i]
      kernel = @workspace_sources.fetch(kernel,kernel) if @workspace_sources
      label = if kernel.zero?
                "decode_op_#{params.first}"
              else
                @prompt_kernels.key(kernel)&.first || KERNELS.fetch(kernel, 'projection')
              end
      if label == 'projection' && ENV['CITRON_PROFILE_WEIGHTS']=='1'
        @weight_labels ||= @weights.values.to_h { |offset,t,_| [offset,t.name.sub(/\Ablk\.\d+\./,'').delete_suffix('.weight')] }
        names = params[4,2].reject(&:zero?).map { |offset| @weight_labels.fetch(offset) }
        label = "projection #{names.join('+')}"
      end
      label = "#{label}_replay" if i.positive? && @dispatches[i].equal?(@dispatches[i-1])
      label
    end

    private

    def record_scalar_grids(ctx)
      @dispatches.each do |kernel,groups,params,independent|
        if independent
          Compute.record_grid_unjoined(ctx,kernel,params.pack('L16'),groups,1,1)
        else
          record_grid(ctx,kernel,params.pack('L16'),groups,1)
        end
      end
    end

    def record_prompt_rows(ctx, previous, width, dispatches)
      Compute.link(ctx, previous.first, @input*4, previous.last*4, width*input_width*4) if previous
      inputs = [[@position*4, width*4]] + extra_inputs.map { |addr,words| [addr*4, width*words*4] }
      inputs.unshift([@input*4, width*input_width*4]) unless previous
      Compute.inputs(ctx, inputs)
      record_input_transform(ctx,width)
      dispatches.each { |kernel,params,groups,n,independent| record_grid(ctx,kernel,params,groups,n,independent) }
    end

    # An independent dispatch has no barrier of its own: the next dispatch
    # does not read its output, and that dispatch's barrier covers both.
    def record_grid(ctx, kernel, params, groups, batch, independent = false)
      x, depth = groups
      if independent
        Compute.record_grid_unjoined(ctx, kernel, params, x, batch, depth || 1)
      else
        Compute.record_grid(ctx, kernel, params, x, batch, depth || 1)
      end
    end

    def select_output(greedy)
      return unless greedy
      blocks = (@output_size + 255) / 256
      values, ids = alloc(blocks), alloc(blocks)
      record(0, blocks, 11, @output, values, ids, @output_size, 256, 0)
      @output = alloc(1)
      record(0, 1, 11, values, alloc(1), @output, blocks, blocks, ids)
      @output_size = 1
    end

    def record_input_transform(ctx,width); end
    def record_aux_outputs(ctx,width); end
    def relocate_extra_schedules(resolve); end
    def pinned_temporaries = [@position,@input,@output,*extra_inputs.map(&:first),*@checkpoints.values]
    def upload_extra_parameters(arena); end
    def record_extra_schedules(ctx, previous, readback); end
    def attention_workspace(stride, slots) = reserve(stride*slots)
    def variant_loader(_shader) = :add_variant
    def weight_layout(tensor) = tile_formats[tensor.type]&.last
    def projection_format(tensor) = tile_formats.fetch(tensor.type, [1]).first
    def extra_transfer_ranges = []
    def attention_shader = 'attention_tile'
    def attention_selection(_x) = [0, @position, @capacity]
    # The words a rotary op reads its position from: the slot, unless a model
    # gives rotary positions of their own.
    def rope_position = @position

    def bits(x) = [x].pack('e').unpack1('L<')

    def reserve(words)
      offset = @words
      @words += words
      offset
    end

    # K/V cache words: in the arena, or in the group's host K/V buffer.
    def reserve_kv(words)
      return reserve(words) unless @host_kv
      offset = @kv_words
      @kv_words += words
      offset
    end

    # Addresses above the Vulkan arena limit identify batch-local scratch until
    # both command schedules have been built, including per-token offsets.
    TEMP_BASE = 1 << 31
    def alloc(words, rows: @batch)
      if @batch >= 64
        offset = @next_temporary
        @temporary[offset] = words * rows
        @next_temporary += words * rows
        raise RangeError, 'temporary layout exceeds uint32' if @next_temporary >= 2**32
      else
        offset = reserve(words * rows)
      end
      @strides[offset] = words
      offset
    end

    def state(words)
      offset = reserve(words)
      @zero << [offset, words]
      offset
    end

    def weight(name)
      key = @layer ? "blk.#{@layer}.#{name}" : name
      return @weights.fetch(key) if @owner
      @weights[key] ||= begin
        t = @model.tensors.fetch(key)
        tile = tile_formats[t.type]
        expand = !%w[F32 F16].include?(t.type) && !tile
        if tile
          cols, rows = t.dims
          raise "unaligned tile matrix #{name}" unless cols % 256 == 0 && rows % 4 == 0
        end
        bytes = weight_row_bytes(t, expand) * t.dims.drop(1).reduce(1, :*)
        [reserve((bytes + 3) / 4), t, expand]
      end
    end

    def projection_layout(cols, rows, first, second)
      [@variants[[first,second]] ||= KERNELS.size + @variants.size, rows/4]
    end

    def fused_projection(x, first, second: nil, residual: 0, extra: [])
      offset, t = first
      cols, rows = t.dims
      raise 'unsupported projection dimensions' unless cols % 256 == 0 && rows % 4 == 0 && rows/4 <= 65535
      qx = @quantized[x] ||= begin
        dest = alloc(10 * cols / 32)
        record(2, cols / 32, x, 0, 0, 0, 0, dest, 0)
        dest
      end
      other = 0
      formats = [projection_format(t), 0]
      if second
        other, u = second
        raise 'incompatible gate and up projections' unless t.dims == u.dims
        formats[1] = projection_format(u)
      end
      kernel, groups = projection_layout(cols, rows, *formats)
      y = alloc(rows)
      record(kernel, groups, x, qx, y, cols, offset, other, residual, 0, @table_offset, rows, *extra)
      y
    end

    def matrix(name, x)
      fused_projection(x, weight(name + '.weight'))
    end

    def output_projection(x) = matrix('output', x)

    def record(kernel, groups, *args)
      @dispatches << [kernel, groups, args + Array.new(16 - args.size, 0)]
    end

    def norm(x, name, dim, heads = 1)
      out = alloc(dim * heads)
      record(0, heads, 0, x, weight(name + '.weight').first, out, dim, @eps)
      out
    end

    def elementwise(op, a, b, size)
      y = alloc(size)
      record(0, (size + 63) / 64, op, a, b, y, size)
      y
    end

    def write_attention_cache(vec,blocks,_dim)
      cache = reserve(@capacity * blocks * 9)
      @kv_layout << [cache,blocks*9,1]
      record(0, blocks, 6, vec, cache, @position, blocks)
      cache
    end

    def attention(x)
      dim, heads, kvheads = %w[key_length head_count head_count_kv].map { |k| meta("attention.#{k}") }
      raise 'unsupported attention head width' unless dim <= 256 && dim % 32 == 0
      qg = matrix('attn_q', x)
      k = matrix('attn_k', x)
      v = matrix('attn_v', x)
      qrot, krot = [[qg, 2*dim, heads, 'q'], [k, dim, kvheads, 'k']].map do |vec, stride, n, name|
        y = alloc(dim * n)
        record(0, n, 5, vec, weight("attn_#{name}_norm.weight").first, y, stride, dim,
               meta('rope.dimension_count'), rope_position, @eps, bits(meta('rope.freq_base')))
        y
      end
      blocks = kvheads * dim / 32
      kc, vc = [krot,v].map { |vec| write_attention_cache(vec,blocks,dim) }
      selected, selected_pos, visible = attention_selection(x)
      out = alloc(dim * heads)
      tiles = (visible + 15) / 16
      # Reuse the partials after each tile-and-merge pair. Long contexts can
      # shrink the attention batch without shrinking the matrix multiply batch.
      stride = heads * tiles * (dim + 2)
      slots = (32 * 1024**2 / (stride * 4)).clamp(1, @batch)
      matrix_prompt = selected.zero? && dim == 256 && @batch % 16 == 0 && @capacity >= 1024
      partial = attention_workspace(stride,slots)
      @strides[partial] = stride
      @partial_slots[partial] = slots
      if matrix_prompt
        splits = (@capacity + 127) / 128
        window = [32, splits].min
        stride = heads * window * (dim+2)
        lanes = [64,@batch].min
        dest = reserve(stride * lanes)
        @strides[dest] = stride
        @partial_slots[dest] = lanes
        merged = alloc(heads * ((splits+window-1)/window) * (dim+2)) if window < splits
        @words = (@words+15) & ~15
        cache_words = window * 128 * kvheads * dim / 2
        @matrix_partials[partial] = [dest, splits, window, reserve(cache_words), reserve(cache_words), merged]
      end
      tile_heads = selected.zero? ? heads : heads / 4
      record(1, [tiles, tile_heads], qrot, kc, vc, partial, selected_pos, dim, kvheads, heads/kvheads, tiles, selected)
      if tiles >= 64
        record(0, heads * (dim/16), 13, partial, qg, out, dim, selected_pos, tiles)
      else
        record(0, heads, 7, partial, qg, out, dim, selected_pos, tiles)
      end
      matrix('attn_output', out)
    end
  end
end
