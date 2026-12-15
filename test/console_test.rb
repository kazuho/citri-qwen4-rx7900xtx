require 'minitest/autorun'
require 'stringio'
require_relative '../lib/citron/console'

class ConsoleTest < Minitest::Test
  # A console that records each write, as Ruby for Windows converts each one.
  class Recorder < StringIO
    attr_reader :writes
    def tty? = true
    def write(*pieces)
      (@writes ||= []) << pieces.join
      super
    end
  end

  def test_incomplete_tail
    assert_equal 0, Citron::Console.incomplete_tail('a'.b)
    assert_equal 1, Citron::Console.incomplete_tail("\xd0".b)
    assert_equal 0, Citron::Console.incomplete_tail("\xd0\x9f".b)
    assert_equal 2, Citron::Console.incomplete_tail("a\xe2\x82".b)
    assert_equal 3, Citron::Console.incomplete_tail("\xf0\x9f\x8d".b)
    assert_equal 0, Citron::Console.incomplete_tail("\x80\x80\x80".b)
  end

  def test_console_writes_whole_characters
    io = Recorder.new(''.b)
    Citron::Console.utf8_stdout(io, windows: true)
    text = "Привіт \u{1f34b}"
    text.b.each_byte { |byte| io.write(byte.chr) }
    assert_equal text.b, io.string
    io.writes.each { |piece| assert piece.dup.force_encoding('UTF-8').valid_encoding?, piece.inspect }
  end

  def test_other_platforms_are_untouched
    io = Recorder.new(''.b)
    Citron::Console.utf8_stdout(io, windows: false)
    refute io.singleton_class.include?(Citron::Console::JoinCharacters)
  end
end
