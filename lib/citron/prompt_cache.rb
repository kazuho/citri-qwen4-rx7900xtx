require 'tmpdir'
require_relative 'generation'

module Citron
  # File-backed checkpoints spill to a file in TMPDIR that is unlinked as soon as
  # it is opened: they cost disk space instead of memory, and the space is
  # freed whenever the process exits. The page cache keeps recent ones warm.
  class SpillFile
    def self.open
      path = File.join(Dir.tmpdir,"citron-#{Process.pid}-#{Random.rand(1<<32).to_s(16)}")
      io = File.open(path,File::RDWR|File::CREAT|File::EXCL,0600)
      File.unlink(path)
      io
    rescue SystemCallError
      io&.close
      raise
    end

    def initialize(slot_bytes)
      @io = self.class.open
      @slot, @free, @refs = slot_bytes, [], []
    end

    # Save each state range directly, without joining a whole checkpoint in RAM.
    def store(parts)
      raise ArgumentError, 'checkpoint larger than its slot' if parts.sum(&:bytesize) > @slot
      index = @free.last || @refs.size
      pos = index*@slot
      parts.each do |data|
        raise IOError, 'short checkpoint write' unless @io.pwrite(data,pos) == data.bytesize
        pos += data.bytesize
      end
      @free.pop
      @refs[index] = 1
      index
    end

    def load(index,sizes)
      pos = index*@slot
      sizes.map do |bytes|
        data = @io.pread(bytes,pos)
        raise IOError, 'short checkpoint read' unless data.bytesize == bytes
        pos += bytes
        data
      end
    end

    # An unkeyed fork may still use a checkpoint held by the parked branch.
    def retain(index) = @refs[index] += 1
    def release(index)
      @refs[index] -= 1
      @free << index if @refs[index].zero?
    end
    def close = @io.close
  end

  # One resident sequence. The token history describes the KV actually written on
  # device, including any accepted draft tokens. Checkpoints only belong to this history.
  class PromptCache
    SPACING = 8192
    MAX_CHECKPOINTS = 32
    Parked = Struct.new(:key, :tokens, :kv, :target, :draft, :checkpoints, :bytes)
    attr_reader :cached_tokens

    def initialize(model, vocab, capacity, draft: nil, looped: nil, langfix: false, gpu_index: nil, sessions: 4, ram_mib: 8192,
                   storage: :ram, images: nil)
      raise ArgumentError, 'cache-sessions must be positive' unless sessions.positive?
      raise ArgumentError, 'cache-storage must be file or ram' unless [:file,:ram].include?(storage)
      @file_backed = storage == :file
      @images = images
      @looped = Weights.loop_adapter(looped) if looped
      @langfix = langfix
      @session_limit, @budget = sessions, ram_mib*1024**2
      @parked = []
      @checkpoints = {}
      @model, @vocab, @capacity, @draft, @gpu_index = model, vocab, capacity, draft, gpu_index
    end

    def close
      trim_parked(0,0)
      release_graph
      @spill&.close
    end

    private def release_graph
      @lifetime&.close
      @lifetime = @configuration = @target = @drafter = nil
      self.checkpoints = {}
    end

    # Replacing the table returns slots that no checkpoint uses any more.
    private def checkpoints=(table)
      if @spill
        live = table.values.map { |target,_| target.first }
        @checkpoints.each_value { |target,_| @spill.release(target.first) unless live.include?(target.first) }
      end
      @checkpoints = table
    end

    # Position 0 has no checkpoint: nil states reset the target.
    private def saved_state(entry)
      target, draft = entry
      return [target,draft] unless @file_backed && target
      slot, sizes, history = target
      parts = @spill.load(slot,sizes)
      draft = [draft[0],draft[1],parts.pop(draft.last)] if draft
      [[parts,history],draft]
    end

    private def snapshot
      target, draft = @target.snapshot, @drafter&.snapshot
      return [target,draft] unless @file_backed

      # The target and drafter share one slot. Keep the embedding history
      # and draft ring positions with the range lengths in memory.
      parts = target.first
      if draft
        first, next_pos, ranges = draft
        parts += ranges
        draft = [first,next_pos,ranges.size]
      end
      @spill ||= SpillFile.new(state_bytes)
      [[@spill.store(parts),parts.map(&:bytesize),target.last],draft]
    end

    def generate(ids, limit, sampling:, seed:, reuse:, key: nil, timings: nil, &emit)
      sampling = sampling.for_generation(@vocab, ids)
      bind(sampling,ids.size-1)
      boundary = ids.size - 1
      position = select_session(key,ids,boundary,reuse)
      unless position == @target.position
        target_state, draft_state = saved_state(@checkpoints[position])
        @target.rewind(position,target_state)
        @drafter&.rewind(draft_state)
        self.checkpoints = @checkpoints.reject { |n,_| n > position }
      end
      trim_parked(@session_limit-1, @checkpoints.size*state_bytes)
      @key = key
      @cached_tokens = @target.position
      fresh = ids.size - @cached_tokens - (limit.zero? ? 1 : 0)
      timings&.start_prompt(fresh, @cached_tokens)
      @drafter&.flush_injection
      while @target.position < boundary
        pos = @target.position
        stop = [boundary, (pos / SPACING + 1) * SPACING].min
        if @drafter && stop-pos > 2048
          # Everything before this suffix falls out of the drafter's sliding window.
          @drafter.rewind(nil)
        end
        @target.prefill(ids.slice(pos,stop-pos)) do |first,n|
          timings&.advance_prompt(n)
          next unless @drafter
          offset = [stop-2048-first,0].max
          retained = [n-2048,0].max
          (offset...n).step(32) do |i|
            @drafter.inject(first+i,[32,n-i].min,source_row:i-retained)
          end
        end
        checkpoint(stop)
      end
      if limit.zero?
        timings&.finish_prompt
        return
      end

      rng = Random.new(seed)
      @target.langfix_phase = LangFixPhase.new(@vocab,ids) if @langfix
      row = @target.step(ids.last)
      token = sampling.sample(row,rng)
      timings&.finish_prompt
      if @drafter
        @drafter.inject(boundary,1,defer:true)
        adaptive = DFlash2::AdaptiveWindow.new if sampling.greedy_throughout?
        DFlash2.decode(@target,@drafter,@vocab,token,limit,@capacity,8,sampling,rng,
                       Random.new(seed ^ 0x85ebca6b),0.35,adaptive,&emit)
      else
        limit.times do |i|
          break if Vocab.eog?(@vocab,token)
          yield token
          sampling = sampling.after_token(token)
          token = sampling.sample(@target.step(token),rng) if i+1 < limit
        end
      end
    rescue StandardError
      # A failed dispatch may already have changed part of the device state.
      release_graph
      raise
    end

    private

    def bind(sampling,prompt_tokens)
      # Record the long-prompt schedules once; the same graphs accept short tails.
      batch = Qwen4.prefill_batch(@capacity, model: @model, capacity: @capacity, verifier: !!@draft, looped: @looped)
      candidates = sampling.greedy_throughout? ? 1 : sampling.top_k
      key = [batch,candidates,sampling.presence_penalty,sampling.repetition_penalty]
      return if key == @configuration
      park(@session_limit) if @target
      release_graph
      @lifetime = Compute::Lifetime.new
      draft = DraftGraph.new(@draft,8,target:@model) if @draft
      Graph.extra_vram['DFlash2 drafter'] = draft.vram_bytes if draft
      Qwen4Verifier.open(@model,@capacity,gpu_index:@gpu_index,langfix:@langfix,candidates:candidates,sampling:sampling,
                         taps:draft ? draft.taps : [],batch:batch,ordinary:!draft,looped:@looped,device_features:true,
                         lifetime:@lifetime,prompt_tokens:prompt_tokens) do |target|
        @target = target
        target.images = @images if @images
        draft&.run(buffers:target.draft_buffers,lifetime:@lifetime) { |handle| @drafter = handle }
      end
      @configuration = key
    end

    def reusable(tokens, checkpoints, ids, boundary)
      n = 0
      max = [tokens.size,boundary].min
      n += 1 while n < max && ids[n] == tokens[n]
      return n if n == tokens.size
      checkpoints.keys.select { |pos| pos <= n }.max || 0
    end

    def select_session(key, ids, boundary, reuse)
      live = @target.tokens
      active = reuse && key == @key ? reusable(live,@checkpoints,ids,boundary) : 0
      best = nil
      position = active
      if reuse
        @parked.each do |entry|
          next unless entry.key == key
          n = reusable(entry.tokens,entry.checkpoints,ids,boundary)
          next if key.nil? && n*4 < entry.tokens.size
          best, position = entry, n if n > position
        end
      end
      if best
        @parked.delete_if { |entry| entry.equal?(best) }
        resume(best,position)
      elsif !live.empty? && (key != @key || (reuse && !key && active*2 < live.size))
        park
      end
      if !best && key != @key
        # Different explicit identities have independent rollback histories.
        self.checkpoints = {}
      end
      position
    end

    def resume(entry,position)
      park unless entry.key && entry.key == @key
      @target.transfer_kv(position,entry.kv,entry.tokens.size)
      @target.tokens.replace(entry.tokens.first(position))
      state = position == entry.tokens.size ? [entry.target,entry.draft] : entry.checkpoints.fetch(position)
      target,draft = saved_state(state)
      @target.rewind(position,target)
      @drafter&.rewind(draft)
      self.checkpoints = {}
      @checkpoints = entry.checkpoints.select { |n,_| n <= position }
      @checkpoints.each_value { |t,_| @spill.retain(t.first) } if @file_backed
    ensure
      discard(entry)
    end

    def state_bytes = @target.state_bytes + (@drafter&.state_bytes || 0)
    def parked_bytes = @parked.sum(&:bytes)

    def discard(entry)
      return unless @file_backed
      entry.kv.close
      @spill.release(entry.target.first)
      entry.checkpoints.each_value { |target,_| @spill.release(target.first) }
    end

    def trim_parked(count, reserved_bytes)
      discard(@parked.shift) while !@parked.empty? && (@parked.size > count || parked_bytes+reserved_bytes > @budget)
    end

    def park(max_entries = @session_limit-1)
      tokens = @target.tokens
      return if tokens.empty? || max_entries.zero?
      bytes = @target.kv_bytes(tokens.size) + state_bytes + tokens.size*8
      return if bytes > @budget
      if @key && (old = @parked.find { |entry| entry.key == @key })
        @parked.delete(old)
        discard(old)
      end
      points = @checkpoints.dup
      # A prefill-only request already saved the live end of the sequence.
      tip = points.delete(tokens.size)
      points.shift until points.empty? || bytes + points.size*state_bytes <= @budget
      bytes += points.size*state_bytes
      trim_parked(max_entries-1, bytes)
      kv = @file_backed ? SpillFile.open : []
      begin
        @target.transfer_kv(tokens.size,kv)
        if tip
          target,draft = tip
          @spill&.retain(target.first)
          points[tokens.size] = tip
        else
          target,draft = snapshot
        end
        points.each_value { |state,_| @spill.retain(state.first) } if @file_backed
      rescue StandardError
        kv.close if @file_backed
        raise
      end
      @parked << Parked.new(@key,tokens.dup,kv,target,draft,points,bytes)
    end

    def checkpoint(position)
      kept = @checkpoints.select { |n,_| n % SPACING == 0 }
      bytes = state_bytes
      if bytes > @budget
        self.checkpoints = kept
        return
      end
      kept.shift while !kept.empty? && (kept.size >= MAX_CHECKPOINTS || (kept.size+1)*bytes + parked_bytes > @budget)
      self.checkpoints = kept
      trim_parked(@session_limit-1, (@checkpoints.size+1)*bytes)
      @checkpoints[position] = snapshot
    end
  end
end
