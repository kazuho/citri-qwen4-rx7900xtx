require 'minitest/autorun'
require 'tmpdir'
require_relative '../lib/citron/graph'
require_relative '../lib/citron/images'
require_relative '../lib/citron/prompt_cache'

class DiskCacheTest < Minitest::Test
  # A host-only stand-in for Qwen4Verifier. The real target exposes the same
  # snapshot/rewind/transfer_kv/each_kv contract; here the KV is a list of
  # position-indexed two-byte rows so the disk format can be tested without a
  # GPU. each_kv mirrors the graph: it yields one chunk per KV entry, and `from`
  # reads only the rows added since a token offset.
  class Target
    attr_reader :tokens, :kv
    attr_accessor :images

    def initialize
      @tokens, @kv = [], []
    end

    def position = @tokens.size
    def state_bytes = 8
    def kv_bytes(n) = 2*n
    def snapshot = "state@#{position}"

    def rewind(position, snapshot)
      expected = position.zero? ? [nil, "state@0"] : ["state@#{position}"]
      raise "wrong snapshot #{snapshot.inspect} for #{position}" unless expected.include?(snapshot)
      @tokens.slice!(position..)
      @kv.slice!(position..)
    end

    def prefill(ids)
      n = position
      @tokens.concat(ids)
      ids.size.times { |i| @kv << [n + i].pack('s<') }
      yield n, ids.size
    end

    def transfer_kv(n, data=nil)
      @kv = data ? data.flat_map { |chunk| chunk.scan(/../) } : Array.new(n) { 'kv' }
    end

    def each_kv(tokens, from: 0)
      yield @kv[from...tokens].join
    end
  end

  def setup
    @sampling = Citron::Sampling.new
    @open = ->(*, **, &ready) { ready.call(Target.new) }
  end

  # Records what a session save serializes and what a restore hands back, so
  # the prepared-image round trip can be asserted without a GPU encoder.
  class StubImages
    attr_reader :saved, :restored

    def save_entries(tokens)
      @saved = tokens.select(&:negative?).map do |id|
        {index: (-id - 1) / Citron::Images::SPAN, digest: 'd'.b, embeddings: 'emb'.b,
         positions: [0, 1, 2].pack('L3'), n_pos: 3, count: 1}
      end
    end

    def restore(entries)
      @restored = entries
    end
  end

  def with_cache(ram_mib: 8192, images: nil)
    cache = Citron::PromptCache.new(nil, nil, 32768, sessions: 4, ram_mib: ram_mib, images: images)
    Citron::Qwen4Verifier.stub(:open, @open) { yield cache }
  ensure
    cache&.close
  end

  def test_session_round_trip
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'slot.session')
      with_cache do |cache|
        cache.generate([1, 2, 3, 4], 0, sampling: @sampling, seed: 1, reuse: true)
        tokens, bytes = cache.save_session(path, fingerprint: 'model-fp')
        assert_equal 3, tokens
        assert_equal File.size(path) + File.size("#{path}.kv"), bytes
      end
      with_cache do |cache|
        cache.load(sampling: @sampling)
        restored, bytes = cache.restore_session(path, fingerprint: 'model-fp')
        assert_equal [3, File.size(path) + File.size("#{path}.kv")], [restored, bytes]
        assert_equal 3, cache.live_tokens
        assert_equal 3, cache.cached_tokens
        # continuing a chain that extends the restored tokens reuses the live state
        cache.generate([1, 2, 3, 4], 0, sampling: @sampling, seed: 1, reuse: true)
        assert_equal 3, cache.cached_tokens
      end
    end
  end

  def test_checkpoint_table_round_trips_to_disk
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'slot.session')
      with_cache do |cache|
        cache.generate([1, 2, 3, 4], 0, sampling: @sampling, seed: 1, reuse: true)
        cache.save_session(path, fingerprint: 'model-fp')
        assert File.exist?("#{path}.ckpt.3"), 'expected a turn-boundary checkpoint beside the session'
      end
      with_cache do |cache|
        cache.load(sampling: @sampling)
        cache.restore_session(path, fingerprint: 'model-fp')
        checkpoints = cache.instance_variable_get(:@checkpoints)
        assert_equal({3 => ['state@3', nil]}, checkpoints)
      end
    end
  end

  def test_restore_rejects_a_different_model_or_graph_configuration
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'slot.session')
      with_cache do |cache|
        cache.generate([1, 2, 3, 4], 0, sampling: @sampling, seed: 1, reuse: true)
        cache.save_session(path, fingerprint: 'model-fp')
      end
      with_cache do |cache|
        cache.load(sampling: Citron::Sampling.new(temperature: 0))
        error = assert_raises(ArgumentError) { cache.restore_session(path, fingerprint: 'model-fp') }
        assert_match(/configuration mismatch/, error.message)
      end
      with_cache do |cache|
        cache.load(sampling: @sampling)
        error = assert_raises(ArgumentError) { cache.restore_session(path, fingerprint: 'other-model') }
        assert_match(/another model/, error.message)
      end
    end
  end

  # An incremental save must append only the new KV rows: the committed prefix
  # of the log stays byte-identical and the file grows by the delta alone.
  def test_incremental_save_appends_only_the_new_kv_suffix
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'slot.session')
      with_cache do |cache|
        cache.generate([1, 2, 3, 4], 0, sampling: @sampling, seed: 1, reuse: true)
        cache.save_session(path, fingerprint: 'model-fp')
        committed = File.binread("#{path}.kv")
        cache.generate([1, 2, 3, 4, 5, 6], 0, sampling: @sampling, seed: 1, reuse: true)
        tokens, = cache.save_session(path, fingerprint: 'model-fp')
        assert_equal 5, tokens
        log = File.binread("#{path}.kv")
        assert_equal committed, log.byteslice(0, committed.bytesize),
                     'an incremental save must not rewrite the committed KV'
        # one record header (25 bytes) plus the two new two-byte rows
        assert_equal committed.bytesize + 25 + 4, log.bytesize
      end
    end
  end

  # The incrementally saved session must restore exactly the KV of a session
  # saved in one full write: lossless, entry for entry.
  def test_incremental_session_restores_the_same_kv_as_a_full_save
    Dir.mktmpdir do |dir|
      incremental = File.join(dir, 'inc.session')
      fresh = File.join(dir, 'fresh.session')
      with_cache do |cache|
        cache.generate([1, 2, 3, 4, 5, 6], 0, sampling: @sampling, seed: 1, reuse: true)
        cache.save_session(fresh, fingerprint: 'model-fp')
      end
      with_cache do |cache|
        cache.generate([1, 2, 3, 4], 0, sampling: @sampling, seed: 1, reuse: true)
        cache.save_session(incremental, fingerprint: 'model-fp')
        cache.generate([1, 2, 3, 4, 5, 6], 0, sampling: @sampling, seed: 1, reuse: true)
        cache.save_session(incremental, fingerprint: 'model-fp')
      end
      kv = lambda do |path|
        with_cache do |cache|
          cache.load(sampling: @sampling)
          cache.restore_session(path, fingerprint: 'model-fp')
          cache.instance_variable_get(:@target).kv
        end
      end
      assert_equal kv.call(fresh), kv.call(incremental)
    end
  end

  # A crash mid-append leaves an uncommitted tail in the log; the previous
  # commit must stay restorable, and the next save must discard the tail.
  def test_a_crashed_save_leaves_the_previous_commit_restorable
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'slot.session')
      with_cache do |cache|
        cache.generate([1, 2, 3, 4], 0, sampling: @sampling, seed: 1, reuse: true)
        cache.save_session(path, fingerprint: 'model-fp')
      end
      committed = File.size("#{path}.kv")
      # Simulate a crashed append: a record header beyond the commit point whose
      # payload never made it to disk.
      File.open("#{path}.kv", 'ab') { |kv| kv.write([0, 0, 3, 100].pack('CQ<Q<Q<') + 'partial'.b) }
      with_cache do |cache|
        cache.load(sampling: @sampling)
        restored, = cache.restore_session(path, fingerprint: 'model-fp')
        assert_equal 3, restored
      end
      with_cache do |cache|
        cache.load(sampling: @sampling)
        cache.restore_session(path, fingerprint: 'model-fp')
        cache.generate([1, 2, 3, 4, 5, 6], 0, sampling: @sampling, seed: 1, reuse: true)
        tokens, = cache.save_session(path, fingerprint: 'model-fp')
        assert_equal 5, tokens
        assert_equal committed + 25 + 4, File.size("#{path}.kv"),
                     'the next save must truncate the uncommitted tail and append the delta'
      end
    end
  end

  # D3: a vision session stores its prepared images; restore rebuilds them so
  # the rope replays positions from the token history without re-encoding.
  def test_vision_session_round_trips_prepared_images
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'vision.session')
      saved = StubImages.new
      with_cache(images: saved) do |cache|
        cache.generate([-1, 2, 3], 0, sampling: @sampling, seed: 1, reuse: true)
        tokens, = cache.save_session(path, fingerprint: 'model-fp')
        assert_equal 2, tokens
      end
      restored = StubImages.new
      with_cache(images: restored) do |cache|
        cache.load(sampling: @sampling)
        cache.restore_session(path, fingerprint: 'model-fp')
        assert_equal 2, cache.live_tokens
        assert_equal saved.saved, restored.restored, 'prepared images must round trip byte-for-byte'
      end
    end
  end

  # A vision session restored without an encoder cannot resolve its image
  # tokens: reject before touching the graph.
  def test_vision_session_without_an_encoder_is_rejected
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'vision.session')
      with_cache(images: StubImages.new) do |cache|
        cache.generate([-1, 2, 3], 0, sampling: @sampling, seed: 1, reuse: true)
        cache.save_session(path, fingerprint: 'model-fp')
      end
      with_cache do |cache|
        cache.load(sampling: @sampling)
        error = assert_raises(ArgumentError) { cache.restore_session(path, fingerprint: 'model-fp') }
        assert_match(/image tokens/, error.message)
      end
    end
  end

  # A divergent token history cannot be appended: the save must rewrite the log
  # (reset + full KV) and the session must still restore losslessly.
  def test_divergent_history_rewrites_the_kv_log
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'slot.session')
      with_cache do |cache|
        cache.generate([1, 2, 3, 4], 0, sampling: @sampling, seed: 1, reuse: true, key: 'A')
        cache.save_session(path, fingerprint: 'model-fp')
        cache.generate([7, 8, 9, 10], 0, sampling: @sampling, seed: 1, reuse: true, key: 'B')
        tokens, = cache.save_session(path, fingerprint: 'model-fp')
        assert_equal 3, tokens
      end
      with_cache do |cache|
        cache.load(sampling: @sampling)
        restored, = cache.restore_session(path, fingerprint: 'model-fp')
        assert_equal 3, restored
        assert_equal 3, cache.live_tokens
        target = cache.instance_variable_get(:@target)
        assert_equal [7, 8, 9], target.tokens
      end
    end
  end

  # The native transfer_kv takes eight arguments (ctx, offset, scratch, chunk,
  # bytes, data, position, restore). each_kv must match that arity or every
  # disk save dies with an ArgumentError inside the slot protocol.
  def test_each_kv_matches_native_transfer_kv_arity
    graph = Citron::Graph.allocate
    graph.instance_variable_set(:@kv_layout, [[0, 4, 1]])
    graph.instance_variable_set(:@kv_scratch, [16, 32])
    original = Citron::Compute.method(:transfer_kv)
    received = nil
    Citron::Compute.define_singleton_method(:transfer_kv) do |ctx, offset, scratch, chunk, bytes, data, position, restore|
      received = [ctx, offset, scratch, chunk, bytes, data, position, restore]
      'chunk-data'
    end
    ctx = Object.new
    chunks = []
    begin
      graph.each_kv(ctx, 8, from: 0) { |chunk| chunks << chunk }
    ensure
      Citron::Compute.define_singleton_method(:transfer_kv, original)
    end
    assert_equal ['chunk-data'], chunks
    assert_equal [ctx, 0, 64, 128, 128, nil, nil, false], received
  end

  # replay_kv must hand restore an indexable Array, not a lazy Enumerator:
  # Graph#transfer_kv reads chunks by position (kv[pos]).
  def test_replay_kv_returns_an_indexable_array
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'slot.session')
      with_cache do |cache|
        cache.generate([1, 2, 3, 4], 0, sampling: @sampling, seed: 1, reuse: true)
        cache.save_session(path, fingerprint: 'model-fp')
        committed = File.size("#{path}.kv")
        chunks, total = cache.send(:replay_kv, "#{path}.kv", committed)
        assert_kind_of Array, chunks
        assert_operator total, :>, 0
        chunks.each { |c| assert_kind_of String, c }
      end
    end
  end
end