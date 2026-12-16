require_relative 'qwen4_prompt_graph'
require_relative 'dflash2'

module Citron
  module Generation
    extend self

    def run(path, prompt, limit=nil, context_size: nil, gpu_index: nil, draft: nil, langfix: false, looped: nil, sampling: nil,
            seed: draft ? 42 : 1, prefill_batch: nil, dflash2_confidence: nil, dflash2_width: nil, dflash2_adaptive: nil, **sampling_options)
      text = prompt.respond_to?(:read) ? prompt.read : File.binread(prompt)
      sampling ||= Sampling.for_prompt(text, draft: draft, **sampling_options)
      start = clock
      model = GGUF.new(path)
      capacity = context_size || 262_144
      validate_model(model, capacity)
      vocab = Vocab.open(path)
      ids = Vocab.tokens(vocab, sampling.format_prompt(text))
      generate(model, vocab, ids, limit, sampling: sampling, capacity: capacity, draft: draft, langfix: langfix, looped: looped,
               seed: seed, prefill_batch: prefill_batch, gpu_index: gpu_index, start: start,
               dflash2_width: dflash2_width, dflash2_confidence: dflash2_confidence, dflash2_adaptive: dflash2_adaptive) do |id|
        STDOUT.write(Vocab.piece(vocab,id))
        STDOUT.flush
      end
    ensure
      Vocab.close(vocab) if vocab
    end

    def validate_model(model, capacity)
      raise ArgumentError, 'expected a qwen4exp checkpoint' unless model.metadata['general.architecture'] == 'qwen4exp'
      maximum = model.metadata.fetch('qwen4exp.context_length')
      raise ArgumentError, "context size must be between 1 and #{maximum}" unless capacity.between?(1,maximum)
    end

    def generate(model, vocab, ids, limit, sampling:, capacity:, draft: nil, langfix: false, looped: nil, seed: draft ? 42 : 1,
                 gpu_index: nil, prefill_batch: nil, dflash2_width: nil, dflash2_confidence: nil,
                 dflash2_adaptive: nil, start: clock, &emit)
      raise ArgumentError, 'expected a positive output limit' if limit && !limit.positive?
      if !draft && [dflash2_confidence, dflash2_width, dflash2_adaptive].any? { |value| !value.nil? }
        raise ArgumentError, 'DFlash2 options require --draft'
      end
      sampling = sampling.for_generation(vocab, ids)
      width = dflash2_width || 8
      confidence = dflash2_confidence || 0.35
      adaptive = dflash2_adaptive.nil? ? sampling.greedy_throughout? : dflash2_adaptive
      raise ArgumentError, '--dflash2-width must be 2, 4 or 8' unless [2,4,8].include?(width)
      raise ArgumentError, '--dflash2-confidence must be between 0 and 1' unless confidence.between?(0,1)
      raise ArgumentError, 'adaptive verification requires greedy generation' if adaptive && !sampling.greedy_throughout?
      raise ArgumentError, 'DFlash2 needs a prefill batch of at least 8' if draft && prefill_batch && prefill_batch < 8
      available = capacity - ids.size
      raise ArgumentError, "prompt has #{ids.size} tokens but the context holds #{capacity}" if available.negative?
      return if available.zero?
      limit = [limit || capacity, available].min
      batch = prefill_batch || Qwen4.prefill_batch(ids.size, model: model, capacity: capacity, verifier: !!draft, looped: looped)
      looped = Weights.loop_adapter(looped) if looped
      if draft
        speculative(model, vocab, ids, limit, draft, sampling, capacity, batch, seed, langfix: langfix, gpu_index: gpu_index, looped: looped, width: width, confidence: confidence, adaptive: adaptive, &emit)
      else
        ordinary(model, vocab, ids, limit, start, sampling, capacity, batch, seed, langfix: langfix, gpu_index: gpu_index, looped: looped, &emit)
      end
    end

    private

    def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC)

    def collect_gpu_times(active, method, sums = Hash.new(0.0))
      active.each { |graph,ctx,_| graph.public_send(method,ctx).each { |name,ms| sums[name] += ms } }
      sums
    end

    def report_gpu_times(sums, label)
      sums.sort_by { |_,ms| -ms }.each { |name,ms| warn "%s %-24s %8.3f ms" % [label,name,ms] }
    end

    def with_groups(groups, gpu_index, active = [], &work)
      return yield(active) if active.size == groups.size
      graph = groups.fetch(active.size)
      previous = [active.last[1], active.last[0].output] unless active.empty?
      graph.run(resident: true, previous: previous, gpu_index: gpu_index, readback: active.size+1 == groups.size) do |ctx, arena, device|
        warn device if active.empty?
        with_groups(groups, gpu_index, active + [[graph,ctx,arena]], &work)
      end
    end

    def ordinary(model, vocab, ids, limit, start, sampling, capacity, batch, seed, langfix:, gpu_index:, looped:)
      layers = model.metadata.fetch('qwen4exp.block_count') - model.metadata.fetch('qwen4exp.nextn_predict_layers')
      embedding = Qwen4Embedding.new(model)
      graphs = Qwen4CompletionGraph.groups(model,0...layers,capacity,batch,looped:looped,prompt_tokens:ids.size-1,prompt_cache_layer:layers-1)
      greedy = sampling.greedy_throughout?
      top_k = sampling.top_k
      rng = Random.new(seed)
      graphs << Qwen4.new(model, [], capacity, logits: true, langfix: langfix, greedy: greedy, candidates: greedy ? 0 : top_k, sampling: sampling)
      phase = LangFixPhase.new(vocab,ids) if langfix
      with_groups(graphs, gpu_index) do |active|
        chain = active.map { |_,ctx,_| ctx }
        gib = 1024.0**3
        warn 'target device arenas %.3f GiB including %.3f GiB of weights, host transfers %.2f MiB' %
          [(graphs.sum(&:resident_arena_bytes)+graphs.first.workspace_bytes.to_i)/gib,graphs.sum(&:resident_weight_bytes)/gib,
           active.sum { |_,_,arena| arena.bytesize } / 1024.0**2]
        ready = clock
        warn 'ready after %.3f s, %d prompt tokens, batch %d, context %d' % [ready-start, ids.size, batch, capacity]
        pos = generated = 0
        full_times = Hash.new(0.0) if ENV['CITRON_PROFILE_PROMPT'] == 'full'
        rope = RotaryPositions.new
        widths = [[batch,1]] + graphs.first.tail_modes
        prompt_start = clock
        prefill_seconds = prompt_eval_seconds = nil
        widths.each do |width, mode|
          while width > 1 && pos+width < ids.size
            embedding.write_inputs(active,ids.slice(pos,width))
            positions = (pos...pos+width).to_a.pack('L<*')
            active[0...-1].each do |g,_,arena|
              arena[g.position*4,positions.bytesize] = positions
            end
            Qwen4Embedding.write_rope(active[0...-1],rope.append(ids.slice(pos,width)))
            Compute.check(Compute.run_chain(chain,active.size-1,mode))
            collect_gpu_times(active[0...-1], :prompt_times, full_times) if full_times && mode == 1
            pos += width
          end
          if mode == 1 && ENV['CITRON_PROFILE_PROMPT'] && pos > 0
            report_gpu_times(collect_gpu_times(active[0...-1], :prompt_times), 'last batch')
            report_gpu_times(full_times, "first #{pos} prompt tokens") if full_times
          end
        end
        id = ids[pos]
        history = ids.last(Sampling::HISTORY+1)[0...-1] if sampling.penalties?
        first = last = nil
        decode_times = Hash.new(0.0) if ENV['CITRON_PROFILE'] == 'decode'
        profiled_steps = 0
        loop do
          prefill_seconds = clock-prompt_start if pos == ids.size-1
          embedding.write_inputs(active,[id])
          position = [pos].pack('L<')
          active.each do |g,_,arena|
            arena[g.position*4,4] = position
          end
          Qwen4Embedding.write_rope(active,rope.append([id]))
          pos += 1
          graphs.last.write_langfix_phase(active.last.last,phase,[id]) if phase && pos >= ids.size
          if history && pos >= ids.size
            history = graphs.last.write_penalty_history(active.last.last, history, [id])
          end
          Compute.check(Compute.run_chain(chain, pos < ids.size ? active.size-1 : active.size, 0))
          prompt_eval_seconds = clock-prompt_start if pos == ids.size
          if pos < ids.size
            id = ids[pos]
            next
          end
          if decode_times && generated.between?(1,32)
            collect_gpu_times(active, :gpu_times, decode_times)
            profiled_steps += 1
            if (path = ENV['CITRON_PROFILE_TICKS'])
              File.open(path, generated == 1 ? 'w' : 'a') do |f|
                active.each_with_index do |(g,ctx,_),group|
                  g.gpu_ticks(ctx).each { |label,a,b| f.puts [generated,group,label,'%.0f' % a,'%.0f' % b].join("\t") }
                end
              end
            end
          end
          addr = graphs.last.output*4
          if greedy
            id = active.last.last[addr,4].unpack1('L<')
          else
            row = active.last.last[addr,8*top_k]
            id = sampling.sample(row,rng)
          end
          break if Vocab.eog?(vocab,id)
          yield id
          sampling = sampling.after_token(id)
          last = clock
          first ||= last
          generated += 1
          break if generated == limit
        end
        if profiled_steps.positive?
          report_gpu_times(decode_times.transform_values { |total| total/profiled_steps }, "mean of #{profiled_steps} decode steps")
        elsif ENV['CITRON_PROFILE'] && !ENV['CITRON_PROFILE_PROMPT']
          report_gpu_times(collect_gpu_times(active, :gpu_times), 'last token')
        end
        warn 'generated %d tokens' % generated
        if ids.size > 1
          warn 'prefill %d tokens at batch %d in %.3f s (%.1f tokens/s)' %
            [ids.size-1,batch,prefill_seconds,(ids.size-1)/prefill_seconds]
        end
        warn 'prompt eval %d tokens in %.3f s (%.1f tokens/s)' % [ids.size,prompt_eval_seconds,ids.size/prompt_eval_seconds]
        warn 'first token %.3f s from ready' % (first-ready) if first
        warn 'decode %.3f emitted tokens/s after first token' % ((generated-1)/(last-first)) if generated > 1
      end
    ensure
      embedding&.close
    end

    def speculative(model, vocab, ids, limit, draft, sampling, capacity, batch, seed, langfix:, gpu_index:, looped:, width:, confidence:, adaptive:)
      adaptive = DFlash2::AdaptiveWindow.new if adaptive
      rng,draft_rng = Random.new(seed),Random.new(seed ^ 0x85ebca6b)
      graph = DraftGraph.new(draft,width,target:model)
      Graph.extra_vram['DFlash2 drafter'] = graph.vram_bytes
      taps = graph.taps
      candidates = sampling.greedy_throughout? ? 1 : sampling.top_k
      Qwen4Verifier.open(model,capacity,gpu_index:gpu_index,langfix:langfix,candidates:candidates,sampling:sampling,taps:taps,looped:looped,batch:batch,device_features:true,prompt_tokens:ids.size-1) do |v|
        graph.run(buffers:v.draft_buffers) do |handle|
          warn "#{v.device}, DFlash2 width #{width}, confidence #{confidence}, target input layers #{taps.join(',')}"
          start = clock
          times = Hash.new(0.0) if ENV['CITRON_PROFILE_PROMPT']=='full'
          timed_tokens = 0
          injection_seconds = 0.0
          v.prefill(ids[0...-1]) do |pos,n|
            if times && n==batch
              v.accumulate_prefill_times(times)
              timed_tokens += n
            end
            next if pos+n<=ids.size-2048
            injection_start = clock
            retained = [n-2048,0].max
            ([ids.size-2048-pos,0].max...n).step(32) do |offset|
              count = [32,n-offset].min
              handle.inject(pos+offset,count,source_row:offset-retained)
            end
            injection_seconds += clock-injection_start
          end
          prefill_seconds = clock-start
          v.langfix_phase = LangFixPhase.new(vocab,ids) if langfix
          first_row = v.step(ids.last)
          prompt_eval_seconds = clock-start
          handle.inject(ids.size-1,1,defer:true)
          anchor = sampling.sample(first_row,rng)
          first = clock
          rounds,emitted,proposed,accepted,elapsed = DFlash2.decode(v,handle,vocab,anchor,limit,capacity,width,sampling,rng,draft_rng,confidence,adaptive) { |id| yield id }
          secs = clock-first
          if times
            times.sort_by { |_,ms| -ms }.each { |name,ms| warn "prefill GPU %d tokens %-28s %.3f ms" % [timed_tokens,name,ms] }
          end
          warn "prefill %d tokens at batch %d in %.3f s (%.1f tokens/s), including %.3f s drafter injection" %
            [ids.size-1,batch,prefill_seconds,(ids.size-1)/prefill_seconds,injection_seconds] if ids.size>1
          warn 'prompt eval %d tokens in %.3f s (%.1f tokens/s)' % [ids.size,prompt_eval_seconds,ids.size/prompt_eval_seconds]
          warn "prompt %d, first token %.3f s (%.1f input tokens/s), %d emitted, %.2f emitted tokens/s" %
            [ids.size,first-start,ids.size/(first-start),emitted,[emitted-1,0].max/secs]
          if rounds>0
            warn "adaptive window: #{adaptive.shortened} shorter, #{adaptive.lengthened} longer than confidence cutoff" if adaptive
            warn "%d rounds, %d/%d accepted, %.3f emitted tokens/round" % [rounds,accepted,proposed,(emitted-1).to_f/rounds]
            elapsed.each { |name,time| warn "%.3f ms/round %s" % [time*1000/rounds,name] }
          end
        end
      end
    end
  end
end
