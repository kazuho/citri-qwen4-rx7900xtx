require_relative 'qwen4'

module Citron
  # Long-prompt groups share working memory among consecutive layers. A
  # speculative group also exposes one layer's features to the draft model.
  class Qwen4PromptGraph < Qwen4
    LOOP_MIXERS = [15,19,23,27].freeze

    # RADV exposes a 32-bit storage buffer range, and the Windows driver a
    # 2 GiB buffer size (Compute::MAX_ARENA_BYTES). Larger context allocations
    # may require fewer layers in an arena, even with compact weights.
    def self.groups(model, layers, capacity, batch, taps: nil, looped: nil, **options)
      if looped && (layers.to_a != (0...40).to_a ||
          model.metadata.values_at('qwen4exp.embedding_length','qwen4exp.hyper_connection.count','qwen4exp.expert_count') != [2048,4,256])
        raise ArgumentError, '--looped requires the 40-layer, four-stream Qwen4-35B-A3B'
      end
      options[:taps] = taps if taps
      options[:adapter] = looped if looped
      sections = looped ? [[0...12,1],[12...28,3],[28...40,1]] : [[layers,1]]
      groups = []
      sections.each do |section,visits|
        slices = []
        section.each do |layer|
          if slices.empty? || slices.last.size == 8 || (looped && LOOP_MIXERS.include?(layer)) ||
             (taps&.include?(layer) && slices.last.any? { |i| taps.include?(i) })
            slices << []
          end
          slices.last << layer
        end
        anchor = groups.last
        slices = slices.flat_map { |slice| build_slice(model,slice,capacity,batch,options,visits) }
        slices.transpose.each_with_index do |pass,i|
          if i.positive?
            # The entry uses the prelude output. All four mixers read the previous pass's exit.
            pass.each { |g| g.reference = groups.last }
            pass.first.reference = anchor
          end
          groups.concat(pass)
        end
      end
      bytes = groups.map(&:scratch_bytes).compact.max
      groups.each { |g| g.workspace_bytes = bytes } if bytes
      groups
    end

    def self.build_slice(model,slice,capacity,batch,options,visits)
      copies = []
      split = (slice.size+1)/2
      begin
        visits.times do |pass|
          # Later visits share weights and reserve their state after the previous visit.
          args = options
          if pass.positive?
            args = options.merge(pass:pass,owner:copies.first,start:copies.last.arena_bytes/4)
            args[:taps] = [] if options[:taps]
          end
          graph = new(model,slice,capacity,batch:batch,checkpoints:false,**args)
          break if graph.arena_bytes > Compute::MAX_ARENA_BYTES
          if graph.ple_input && graph.ple_input >> 30 == 1
            i = slice.index { |layer| model.metadata.fetch('qwen4exp.ple.layers').include?(layer) }
            if i && i.positive?
              split = i
              break
            end
          end
          copies << graph
        end
        if copies.size == visits
          copies.first.storage_bytes = copies.last.arena_bytes if visits > 1
          return [copies]
        end
      rescue RangeError => e
        raise unless e.message == 'temporary layout exceeds uint32' && slice.size > 1
      end
      raise RangeError, 'one layer exceeds the arena limit' if slice.size == 1
      [slice.take(split),slice.drop(split)].flat_map { |half| build_slice(model,half,capacity,batch,options,visits) }
    end

    attr_writer :reference
    attr_reader :scratch_bytes, :tail_modes

    # Record a full-size matrix schedule for the aligned part of a known
    # remainder. The final short schedule consumes real tokens only.
    def self.tail_modes(batch, tokens=nil)
      bulk = tokens ? (tokens%batch)/128*128 : (batch >= 1024 ? 512 : 0)
      short = tokens ? tokens%batch%32 : 0
      [[bulk,20],[32,14],[short,21]].select { |width,_| width>1 && width<batch }
    end

    def initialize(model,layers,capacity,batch:,prompt_tokens:nil,adapter:nil,pass:0,**options)
      @tail_modes = self.class.tail_modes(batch,prompt_tokens)
      @shared_scratch = batch >= 1024 && !layers.empty?
      @retain_output = adapter && (layers.last == 11 || (layers.last == 27 && pass < 2))
      if pass.positive?
        @bridge = 'workspace_entry' if layers.first == 12
        @bridge = "mixer.#{layers.first}" if LOOP_MIXERS.include?(layers.first)
      end
      super(model,layers,capacity,batch:batch,**options)
      prepare_loop_bridge(adapter,pass) if @bridge
      @workspace_bytes = @scratch_bytes if @shared_scratch
    end

    private

    def prepare_loop_bridge(adapter,pass)
      entry = @bridge == 'workspace_entry'
      @bridge_data = {}
      load = lambda do |name|
        data = adapter.fetch(name)
        addr = reserve(data.bytesize/4)
        @bridge_data[addr] = data
        addr
      end
      @ref_row = reserve(@batch*8192)
      temp = [reserve(@batch*(entry ? 16384 : 8192)),reserve(@batch*128),reserve(@batch*8192)]
      norm_s = load.call(entry ? 'workspace_entry.norm_s.weight' : "#{@bridge}.norm.weight")
      norm_a = entry ? load.call('workspace_entry.norm_a.weight') : 0
      matrices = entry ? %w[entry_a_t entry_b_t] : %w[mix_a_t mix_b_t]
      gates = entry ? %w[gs_tanh gm_tanh] : %w[one_plus_dkappa_tanh gamma_tanh]
      @bridge_args = [entry ? 1 : 0,@input,@ref_row,*temp,norm_s,norm_a,
                      *matrices.map { |n| load.call("#{@bridge}.#{n}") },
                      *gates.map { |n| load.call("pass.#{pass}.#{@bridge}.#{n}") }]
      @bridge_kernel = prompt_kernel('qwen4_loop')
    end

    def record_input_transform(ctx,width)
      return unless @bridge
      Compute.link(ctx,@reference.ctx,@ref_row*4,@reference.output*4,width*8192*4)
      # Normalize four streams, project 8192 (or 16384) → 128 → 8192,
      # then apply the per-stream RMS match and learned residual gates.
      [4,8,512,4].each_with_index do |groups,phase|
        args = [phase,*@bridge_args].pack('L*').ljust(64, "\0")
        Compute.record_grid(ctx,@bridge_kernel,args,groups,width,1)
      end
    end

    def build_tail_schedules
      full = [@batch,@prompt_base,@prompt_params,@prompt_dispatches]
      @tails = {}
      @tail_modes.each do |width,mode|
        @batch = width
        @expert_order = nil
        yield
        @tails[mode] = [width,@prompt_base,@prompt_params,@prompt_dispatches]
      end
      @batch,@prompt_base,@prompt_params,@prompt_dispatches = full
    end

    def relocate_extra_schedules(resolve)
      @tails&.each_value do |schedule|
        schedule[2] = schedule[2].unpack('L*').map(&resolve).pack('L*')
        schedule.last.each { |op| op[1] = op[1].unpack('L*').map(&resolve).pack('L*') }
      end
    end

    def upload_extra_parameters(arena)
      super
      @bridge_data&.each { |addr,data| arena[addr*4,data.bytesize] = data }
      @tails&.each_value { |_,base,params,_| arena[base*4,params.bytesize] = params }
    end

    def record_extra_schedules(ctx,previous,readback)
      @tails&.each do |mode,(width,_,_,dispatches)|
        Compute.check(Compute.begin_extra(ctx,mode-2))
        record_prompt_rows(ctx,previous,width,dispatches)
        record_aux_outputs(ctx,width)
        Compute.output(ctx,@output*4,width*@output_size*4) if readback
        Compute.check(Compute.finish(ctx))
      end
    end

    # Place large, simultaneously live prompt tensors first. Small intermediate
    # rows can occupy gaps between them in different layers of the group.
    def scratch_prefix(name,words)
      @scratch_prefix ||= {}
      if (entry = @scratch_prefix[name])
        raise 'scratch prefix too small' if words > entry.last
        return entry.first
      end
      address = (1 << 30) + @scratch_prefix.values.sum(&:last)
      @scratch_prefix[name] = [address,words]
      address
    end

    def pack_temporaries(spans, base)
      locations = {}
      regions = []
      private_end = base
      base = (1 << 30) + @scratch_prefix.values.sum(&:last) if @shared_scratch
      stop = base
      spans.sort_by { |addr,(first,_)| [-@temporary.fetch(addr),first] }.each do |addr,(first,last)|
        size = @temporary.fetch(addr)
        start = base
        regions.each do |offset,limit,from,to|
          next if last < from || first > to
          break if start+size <= offset
          start = [start,limit].max
        end
        finish = start+size
        regions.insert(regions.bsearch_index { |r| r.first >= start } || regions.size,[start,finish,first,last])
        locations[addr] = start
        stop = [stop,finish].max
      end
      if @shared_scratch
        @scratch_bytes = (stop-(1 << 30))*4
        raise RangeError, 'scratch exceeds the storage buffer limit' if @scratch_bytes > 0xffff_ffff
        stop = private_end
      end
      [locations,stop]
    end

    # Pipelines sharing the same tensor layout share one specialization. The
    # primary decode pipeline is created before its layout is available.
    def workspace_masks
      return @workspace_masks if @workspace_masks
      kernels = @prompt_kernels.invert
      variants = @variants.invert
      primary = [decode_shader, attention_shader, 'prepare']
      masks = {}
      @workspace_sources = {}
      bind = lambda do |op, words|
        id = op.first
        shared = words.each_index.sum { |i| words[i] >> 30 == 1 ? 1 << i : 0 }
        if id.zero? || (masks.key?(id) && masks[id].last != shared)
          shader, formats = kernels[id]
          shader ||= primary[id] || 'tile_matvec'
          formats ||= variants[id]
          variant = prompt_kernel(shader, formats, storage: shared)
          @workspace_sources[variant] = id
          op[0] = id = variant
        end
        masks[id] = [0xffff ^ shared, shared]
      end
      @dispatches.each { |op| bind.call(op,op[2]) }
      schedules = [@prompt_dispatches,*(@tails || {}).values.map(&:last),*(@verify || {}).values.map(&:last)]
      schedules.compact.each do |schedule|
        schedule.each { |op| bind.call(op,op[1].unpack('L16')) }
      end
      @workspace_masks = masks
    end

    def attention_workspace(stride, slots)
      return super unless @sparse && @batch >= 64
      alloc(stride,rows:slots)
    end

    def pinned_temporaries
      pins = super - [@input,@output]
      pins << @output if @retain_output
      pins << @input if @bridge
      pins
    end
  end

  class Qwen4CompletionGraph < Qwen4PromptGraph
    private

    def pinned_temporaries
      @shared_scratch ? super - [@ple_input] : super
    end

    def pack_temporaries(spans,base)
      spans.fetch(@ple_input)[0] = 0 if @shared_scratch && @ple_input
      super
    end

    def build_prompt_schedule
      super
      build_tail_schedules { super }
    end
  end
end
