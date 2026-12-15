module Citron
  module Console
    # Ruby for Windows converts every write to a console from UTF-8 to
    # UTF-16 on its own, so a character split between two token pieces would
    # print as replacement characters. Hold back an incomplete UTF-8 sequence
    # until the next write.
    module JoinCharacters
      def write(*pieces)
        data = (@citron_tail || ''.b) + pieces.map { |s| s.to_s.b }.join
        keep = Console.incomplete_tail(data)
        @citron_tail = data.byteslice(data.bytesize - keep, keep)
        super(data.byteslice(0, data.bytesize - keep))
      end
    end

    # Bytes at the end of data that start a UTF-8 sequence without finishing it.
    def self.incomplete_tail(data)
      n = data.bytesize
      1.upto([3, n].min) do |back|
        byte = data.getbyte(n - back)
        next if byte & 0xc0 == 0x80
        need = byte >= 0xf0 ? 4 : byte >= 0xe0 ? 3 : byte >= 0xc0 ? 2 : 1
        return back < need ? back : 0
      end
      0
    end

    # Write the response bytes unchanged, as on Linux: Windows would turn LF
    # into CR LF in redirected output, and split characters in a console.
    def self.utf8_stdout(io = STDOUT, windows: Gem.win_platform?)
      return unless windows
      io.binmode
      io.singleton_class.prepend(JoinCharacters) if io.tty?
    end
  end
end
