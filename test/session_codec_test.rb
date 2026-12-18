require 'minitest/autorun'
require 'stringio'
require_relative '../lib/citron/session_codec'

class SessionCodecTest < Minitest::Test
  def roundtrip(obj)
    io = StringIO.new(String.new(encoding: Encoding::BINARY))
    Citron::SessionCodec.dump(obj, io)
    io.rewind
    Citron::SessionCodec.load(io)
  end

  # The exact shape save_session writes: symbol keys, a binary GPU snapshot,
  # an optional draft snapshot and scalar sampling configuration.
  def test_round_trips_the_session_metadata_shape
    metadata = {version: 2, fingerprint: 'model-fp', capacity: 32768,
                configuration: [64, 1, 0.0, 0.5], tokens: [1, 2, 3],
                target: [['state-a'.b, 'state-b'.b], [42, 43]],
                draft: [7, 9, ['draft-1'.b]], kv_bytes: 1024}
    assert_equal metadata, roundtrip(metadata)
  end

  def test_preserves_every_byte_value_losslessly
    bytes = (0..255).to_a.pack('C*')
    result = roundtrip(blob: bytes)
    assert_equal bytes, result[:blob]
    assert_equal Encoding::BINARY, result[:blob].encoding
  end

  def test_preserves_types_and_string_encodings
    result = roundtrip(int: -5, float: 1.0 / 3.0, text: 'héllo', symbol: :key,
                       binary: "\xFF\x00\x7F".b, nothing: nil)
    assert_equal(-5, result[:int])
    assert_equal 1.0 / 3.0, result[:float]
    assert_equal 'héllo', result[:text]
    assert_equal Encoding::UTF_8, result[:text].encoding
    assert_equal :key, result[:symbol]
    assert_equal "\xFF\x00\x7F".b, result[:binary]
    assert_nil result[:nothing]
  end

  def test_stops_exactly_at_the_metadata_boundary
    io = StringIO.new(String.new(encoding: Encoding::BINARY))
    Citron::SessionCodec.dump({tokens: [1, 2, 3]}, io)
    trailing = "leftover KV chunk".b
    io.write(trailing)
    io.rewind
    metadata = Citron::SessionCodec.load(io)
    assert_equal [1, 2, 3], metadata[:tokens]
    assert_equal trailing, io.read  # the codec must not consume past the metadata
  end

  def test_rejects_a_truncated_payload
    io = StringIO.new(String.new(encoding: Encoding::BINARY))
    Citron::SessionCodec.dump({tokens: [1, 2, 3]}, io)
    truncated = StringIO.new(io.string.byteslice(0, io.size - 4))
    assert_raises(ArgumentError) { Citron::SessionCodec.load(truncated) }
  end
end