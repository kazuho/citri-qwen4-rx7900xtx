# frozen_string_literal: true

module Citron
  # Explicit, lossless binary codec for saved session data. It replaces Marshal so a
  # session file decodes without instantiating arbitrary objects. Every value is
  # type-tagged and little-endian; binary GPU snapshots round-trip byte-for-byte.
  module SessionCodec
    NIL    = 0x00
    INT    = 0x01
    FLOAT  = 0x02
    TEXT   = 0x03
    BINARY = 0x04
    ARRAY  = 0x05
    HASH   = 0x06
    SYMBOL = 0x07

    module_function

    def dump(obj, io)
      buf = String.new(encoding: Encoding::BINARY)
      encode(obj, buf)
      io.write(buf)
      obj
    end

    def load(io)
      decode(io)
    end

    def encode(obj, buf)
      case obj
      when nil     then buf << NIL
      when Integer then buf << INT << [obj].pack('q<')
      when Float   then buf << FLOAT << [obj].pack('E')
      when Symbol  then buf << SYMBOL << put_bytes(obj.to_s)
      when String  then buf << (obj.encoding == Encoding::BINARY ? BINARY : TEXT) << put_bytes(obj.b)
      when Array
        buf << ARRAY << [obj.length].pack('Q<')
        obj.each { |element| encode(element, buf) }
      when Hash
        buf << HASH << [obj.length].pack('Q<')
        obj.each { |key, value| encode(key, buf); encode(value, buf) }
      else
        raise ArgumentError, "cannot encode #{obj.class} into a session"
      end
    end

    def decode(io)
      tag = read_byte(io)
      case tag
      when NIL    then nil
      when INT    then read_exact(io, 8).unpack1('q<')
      when FLOAT  then read_exact(io, 8).unpack1('E')
      when TEXT   then read_string(io).force_encoding(Encoding::UTF_8)
      when BINARY then read_string(io).force_encoding(Encoding::BINARY)
      when SYMBOL then read_string(io).force_encoding(Encoding::UTF_8).to_sym
      when ARRAY
        Array.new(read_exact(io, 8).unpack1('Q<')) { decode(io) }
      when HASH
        Hash[Array.new(read_exact(io, 8).unpack1('Q<')) { [decode(io), decode(io)] }]
      else
        raise ArgumentError, "unknown session codec tag #{tag}"
      end
    end

    def put_bytes(bytes)
      [bytes.bytesize].pack('Q<') + bytes
    end

    def read_byte(io)
      byte = io.readbyte
      raise ArgumentError, 'truncated session metadata' if byte.nil?
      byte
    end

    def read_exact(io, n)
      data = io.read(n)
      raise ArgumentError, 'truncated session metadata' unless data && data.bytesize == n
      data
    end

    def read_string(io)
      size = read_exact(io, 8).unpack1('Q<')
      size.zero? ? +'' : read_exact(io, size)
    end
  end
end