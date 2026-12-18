require 'tmpdir'
require_relative 'generation'
require_relative 'session_codec'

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
    SESSION_MAGIC = "CITRON-KV\x03".b
    CHECKPOINT_MAGIC = "CITRON-CKPT\x01".b
    # Append-only KV log record types. A record carries its KV entry index and
    # the token offset it starts at; RESET discards everything before it so a
    # divergent history can rewrite the log without touching the committed
    # prefix of a previous session.
    KV_RECORD = 0
    KV_RESET = 1
    KV_RECORD_HEADER = 25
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
      @restored = false
      @model, @vocab, @capacity, @draft, @gpu_index = model, vocab, capacity, draft, gpu_index
    end

    def close
      trim_parked(0,0)
      release_graph
      @spill&.close
    end

    def loaded? = !@target.nil?

    def live_tokens = @target ? @target.tokens.size : 0

    # Allocate the model and verifier graphs without a prompt. The HTTP server
    # exposes this as POST /v1/load, so the arbiter owns loading before a request.
    def load(sampling:)
      return if loaded?
      bind(sampling, nil)
      @key = nil
      @cached_tokens = 0
      @restored = false
    end

    private def release_graph
      @lifetime&.close
      @lifetime = @configuration = @target = @drafter = nil
      self.checkpoints = {}
      @restored = false
    end

    # Persist the live conversation. The target KV is an append-only log of
    # length-tagged records in "#{path}.kv": a save reads only the KV added
    # since the previous save and appends it, never rewriting the whole KV.
    # The small session state file (which carries the manifest: committed KV
    # size, token count and generation) is written to a temporary file and
    # renamed last, so it is the atomic commit point: a crash mid-append leaves
    # the previous commit restorable, and the uncommitted tail is discarded by
    # the next save. The token/recurrent/draft snapshots are serialized with
    # SessionCodec.
    def save_session(path, fingerprint:)
      raise ArgumentError, 'model is not loaded' unless @target
      tokens = @target.tokens.dup
      raise ArgumentError, 'no live conversation to save' if tokens.empty?
      kv_path = "#{path}.kv"
      kv_bytes = @target.kv_bytes(tokens.size)
      images = @images&.save_entries(tokens)
      previous = read_manifest(path, fingerprint)
      # Only trust the log up to the committed size; a larger file holds an
      # uncommitted tail from a crashed save, a smaller one is unusable.
      committed = previous && File.file?(kv_path) && File.size(kv_path) >= previous[:kv_size] ?
                  previous[:kv_size] : 0
      # Appending is lossless only while the live token history still extends
      # the committed one: a rewind with different tokens changes the prefix KV.
      incremental = !previous.nil? && committed == previous[:kv_size] &&
                    tokens.size >= previous[:tokens].size &&
                    tokens.first(previous[:tokens].size) == previous[:tokens]
      temporary = "#{path}.tmp.#{Process.pid}.#{rand(1 << 32)}"
      begin
        File.open(kv_path, File.exist?(kv_path) ? 'rb+' : 'wb+') do |kv|
          # Discard any uncommitted tail and continue appending at the commit
          # point; truncate leaves the position at the start of the file.
          kv.truncate(committed)
          kv.seek(committed)
          kv.write([KV_RESET,0,0,0].pack('CQ<Q<Q<')) unless incremental
          from = incremental ? previous[:tokens].size : 0
          entry = 0
          @target.each_kv(tokens.size, from: from) do |chunk|
            # Empty deltas add nothing; a full save keeps every entry index on
            # record so the log always describes the complete layout.
            unless incremental && chunk.empty?
              kv.write([KV_RECORD,entry,from,chunk.bytesize].pack('CQ<Q<Q<'))
              kv.write(chunk)
            end
            entry += 1
          end
          kv.flush
          kv.fsync
        end
        metadata = {version: 3, fingerprint: fingerprint, capacity: @capacity, configuration: @configuration,
                    tokens: tokens, target: @target.snapshot, draft: @drafter&.snapshot, images: images,
                    kv_bytes: kv_bytes, kv_size: File.size(kv_path),
                    generation: previous ? previous[:generation] + 1 : 1}
        File.open(temporary, 'wb') do |file|
          file.write(SESSION_MAGIC)
          SessionCodec.dump(metadata, file)
          file.flush
          file.fsync
        end
        File.rename(temporary, path)
        persist_checkpoints(path, fingerprint)
        [tokens.size, File.size(path) + File.size(kv_path)]
      ensure
        File.unlink(temporary) if File.exist?(temporary)
      end
    end

    # Load a saved conversation into the graph the server built with /v1/load.
    # The session is rejected if the model, capacity, draft or graph configuration
    # differs: those layouts cannot be reinterpreted safely. Only the committed
    # prefix of the KV log is replayed; an uncommitted tail from a crashed save
    # is ignored.
    def restore_session(path, fingerprint:)
      raise ArgumentError, 'model is not loaded' unless @target
      kv_path = "#{path}.kv"
      bytes = File.size(path) + (File.file?(kv_path) ? File.size(kv_path) : 0)
      metadata = File.open(path, 'rb') do |file|
        raise ArgumentError, 'not a Citron session file' unless file.read(SESSION_MAGIC.bytesize) == SESSION_MAGIC
        SessionCodec.load(file)
      end
      raise ArgumentError, 'unsupported session version' unless metadata.is_a?(Hash) && metadata[:version] == 3
      raise ArgumentError, 'session belongs to another model' unless metadata[:fingerprint] == fingerprint
      raise ArgumentError, 'session capacity mismatch' unless metadata[:capacity] == @capacity
      raise ArgumentError, 'session graph configuration mismatch' unless metadata[:configuration] == @configuration
      draft = metadata[:draft]
      raise ArgumentError, 'session draft configuration mismatch' unless draft.nil? == @drafter.nil?
      tokens = metadata[:tokens]
      raise ArgumentError, 'invalid session tokens' unless tokens.is_a?(Array) && tokens.size <= @capacity
      # Image tokens resolve against the encoder; a vision session restores its
      # prepared images before the rope replays positions from the token history.
      if tokens.any?(&:negative?)
        raise ArgumentError, 'session contains image tokens' unless @images
        entries = metadata[:images]
        raise ArgumentError, 'session image data is missing' unless entries.is_a?(Array) && !entries.empty?
        @images.restore(entries)
      end
      expected = metadata[:kv_bytes]
      committed = metadata[:kv_size]
      raise ArgumentError, 'invalid session manifest' unless committed.is_a?(Integer) && !committed.negative?
      raise ArgumentError, 'truncated session KV file' unless File.file?(kv_path) && File.size(kv_path) >= committed
      chunks, total = replay_kv(kv_path, committed)
      raise ArgumentError, 'session KV length mismatch' unless total == expected
      @target.transfer_kv(tokens.size, chunks)
      @target.tokens.replace(tokens)
      @target.rewind(tokens.size, metadata[:target])
      @drafter&.rewind(draft)
      self.checkpoints = load_checkpoints(path, fingerprint)
      @key = nil
      @cached_tokens = tokens.size
      @restored = true
      [tokens.size, bytes]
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
      if @restored
        # A restored graph is only valid for the configuration it was saved
        # with. A different sampling config needs a fresh graph; do not park the
        # incompatible GPU layout.
        release_graph if configuration_key(sampling) != @configuration
        @key = key
        @restored = false
      end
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

    def configuration_key(sampling)
      batch = Qwen4.prefill_batch(@capacity, model: @model, capacity: @capacity, verifier: !!@draft, looped: @looped)
      candidates = sampling.greedy_throughout? ? 1 : sampling.top_k
      [batch,candidates,sampling.presence_penalty,sampling.repetition_penalty]
    end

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

    # The session state file doubles as the manifest: it is small, rewritten on
    # every save and renamed atomically last, which makes it the single commit
    # point for the append-only KV log beside it. A stale, corrupt or
    # incompatible manifest simply forces a full rewrite of the log.
    def read_manifest(path, fingerprint)
      return nil unless File.file?(path)
      File.open(path, 'rb') do |file|
        return nil unless file.read(SESSION_MAGIC.bytesize) == SESSION_MAGIC
        metadata = SessionCodec.load(file)
        return nil unless metadata.is_a?(Hash) && metadata[:version] == 3
        return nil unless metadata[:fingerprint] == fingerprint
        return nil unless metadata[:capacity] == @capacity
        return nil unless metadata[:configuration] == @configuration
        return nil unless metadata[:tokens].is_a?(Array)
        return nil unless metadata[:kv_size].is_a?(Integer) && !metadata[:kv_size].negative?
        return nil unless metadata[:generation].is_a?(Integer) && metadata[:generation].positive?
        metadata
      end
    rescue StandardError
      nil
    end

    # Replay the committed prefix of the append-only KV log into one chunk per
    # entry. Records past the committed size are an uncommitted tail from a
    # crashed save and are never read; a record straddling the commit point is
    # uncommitted and stops the replay.
    def replay_kv(kv_path, committed)
      chunks, total = [], 0
      File.open(kv_path, 'rb') do |file|
        while (start = file.pos) < committed
          header = file.read(KV_RECORD_HEADER)
          break unless header && header.bytesize == KV_RECORD_HEADER
          break if start + KV_RECORD_HEADER > committed
          type, entry, _from, size = header.unpack('CQ<Q<Q<')
          break if start + KV_RECORD_HEADER + size > committed
          raise ArgumentError, 'unknown session KV record type' unless [KV_RECORD, KV_RESET].include?(type)
          if type == KV_RESET
            chunks, total = [], 0
            next
          end
          chunk = file.read(size)
          raise ArgumentError, 'truncated session KV' unless chunk && chunk.bytesize == size
          chunks[entry] = (chunks[entry] || +''.b).b << chunk
          total += size
        end
      end
      [chunks.each_with_index.map { |chunk, _| chunk || +''.b }, total]
    end

    # Checkpoint files live beside the session file, one per turn-boundary
    # position, so vram-mux can score and evict them model-agnostically.
    def persist_checkpoints(path, fingerprint)
      Dir.glob("#{path}.ckpt.*").each { |stale| File.unlink(stale) }
      stamp = Time.now.to_i
      @checkpoints.each do |position, states|
        target_state, draft_state = states
        checkpoint_path = "#{path}.ckpt.#{position}"
        temporary = "#{checkpoint_path}.tmp.#{Process.pid}.#{rand(1 << 32)}"
        begin
          File.open(temporary, 'wb') do |file|
            file.write(CHECKPOINT_MAGIC)
            SessionCodec.dump({version: 1, position: position, timestamp: stamp,
                               key: @key, fingerprint: fingerprint}, file)
            SessionCodec.dump(target_state, file)
            SessionCodec.dump(draft_state, file)
            file.flush
            file.fsync
          end
          File.rename(temporary, checkpoint_path)
        ensure
          File.unlink(temporary) if File.exist?(temporary)
        end
      end
    end

    def load_checkpoints(path, fingerprint)
      checkpoints = {}
      Dir.glob("#{path}.ckpt.*").sort.each do |checkpoint_path|
        next unless File.file?(checkpoint_path)
        File.open(checkpoint_path, 'rb') do |file|
          unless file.read(CHECKPOINT_MAGIC.bytesize) == CHECKPOINT_MAGIC
            raise ArgumentError, 'not a Citron checkpoint file'
          end
          metadata = SessionCodec.load(file)
          unless metadata.is_a?(Hash) && metadata[:version] == 1
            raise ArgumentError, 'unsupported checkpoint version'
          end
          unless metadata[:fingerprint] == fingerprint
            raise ArgumentError, 'checkpoint belongs to another model'
          end
          position = metadata[:position]
          checkpoints[position] = [SessionCodec.load(file), SessionCodec.load(file)]
        end
      end
      checkpoints
    end
  end
end
