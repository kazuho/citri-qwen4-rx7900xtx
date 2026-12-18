require 'minitest/autorun'
require 'tmpdir'
require_relative '../lib/citron/server'

# End-to-end test of the vram-mux slot protocol against a real PromptCache:
# a conversation is saved through /slots/0, the model is swapped for a fresh
# one, and the session is restored through /slots/0 again. Host-only — the KV
# target is a stub, so no GPU is required. This is the storage track's E2E:
# it proves the append-only session format survives a model swap losslessly.
class SlotE2ETest < Minitest::Test
  Request = Struct.new(:path, :request_method, :body, :query) do
    def [](name) = (name == 'content-type' ? 'application/json' : nil)
  end
  Response = Struct.new(:status, :body, :chunked) do
    def []=(key, value)
      (@headers ||= {})[key] = value
    end
  end

  # Host-only stand-in for Qwen4Verifier (mirrors disk_cache_test's Target):
  # KV is a list of position-indexed two-byte rows so the disk format can be
  # exercised without a GPU. each_kv honours the `from` offset for incremental
  # saves, exactly as the real graph does.
  class Target
    attr_reader :tokens, :kv

    def initialize
      @tokens, @kv = [], []
    end

    def position = @tokens.size
    def state_bytes = 8
    def kv_bytes(n) = 2 * n
    def snapshot = "state@#{position}"

    def rewind(position, snapshot)
      expected = position.zero? ? [nil, 'state@0'] : ["state@#{position}"]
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

    def transfer_kv(n, data = nil)
      @kv = data ? data.flat_map { |chunk| chunk.scan(/../) } : Array.new(n) { 'kv' }
    end

    def each_kv(tokens, from: 0)
      yield @kv[from...tokens].join
    end
  end

  def setup
    @server = Citron::Server.allocate
    @server.instance_variable_set(:@capacity, 128)
    @server.instance_variable_set(:@name, 'test-model')
    @server.instance_variable_set(:@slot, Mutex.new)
    @server.instance_variable_set(:@fingerprint, 'model-fp')
  end

  def with_cache
    cache = Citron::PromptCache.new(nil, nil, 128, sessions: 1, ram_mib: 64)
    open = ->(*, **, &ready) { ready.call(Target.new) }
    Citron::Qwen4Verifier.stub(:open, open) { yield cache }
  ensure
    cache&.close
  end

  def slot(action, filename)
    res = Response.new(200)
    req = Request.new('/slots/0', 'POST',
                      JSON.generate({model: 'test-model', filename: filename}),
                      { 'action' => action })
    @server.handle(req, res)
    [res.status, res.body]
  end

  # Save through /slots/0 on one model, then restore through /slots/0 on a
  # second (fresh) model: the conversation comes back with its tokens and its
  # KV, so generation can continue without a full prefill.
  def test_save_then_restore_round_trips_through_the_slot_protocol
    Dir.mktmpdir do |dir|
      @server.instance_variable_set(:@slot_save_path, dir)
      sampling = Citron::Sampling.new

      # First model: build a conversation and save it through the slot protocol.
      with_cache do |cache|
        cache.generate([1, 2, 3, 4], 0, sampling: sampling, seed: 1, reuse: true)
        @server.instance_variable_set(:@cache, cache)
        status, body = slot('save', 'e2e.session')
        assert_equal 200, status
        saved = JSON.parse(body)
        assert_equal 3, saved['n_saved']
        assert_operator saved['n_written'], :>, 0
        assert File.file?(File.join(dir, 'e2e.session')), 'session state file must exist'
        assert File.file?(File.join(dir, 'e2e.session.kv')), 'append-only KV log must exist'
        refute_empty Dir.glob(File.join(dir, 'e2e.session.ckpt.*')),
                     'turn-boundary checkpoints must be persisted beside the session'
      end

      # Second model: restore the saved conversation through the slot protocol.
      with_cache do |cache|
        cache.load(sampling: sampling)
        @server.instance_variable_set(:@cache, cache)
        status, body = slot('restore', 'e2e.session')
        assert_equal 200, status
        restored = JSON.parse(body)
        assert_equal 3, restored['n_restored']
        assert_operator restored['n_read'], :>, 0
        assert_equal 3, cache.live_tokens
        assert_equal 3, cache.cached_tokens
      end
    end
  end
end