require_relative 'native'

module Citron
  module Compute
    # The server owns these resources across requests. Release children before their device.
    class Lifetime
      def initialize = @cleanup = []
      def defer(&cleanup) = @cleanup << cleanup
      def close
        @cleanup.pop.call until @cleanup.empty?
      end
    end

    # Host checkpoints use compact staging. Absolute-position target KV stays on the GPU.
    SAVE_STATE = 22
    LOAD_STATE = 23

    def self.record_state_transfers(ctx, ranges)
      [[SAVE_STATE,:output],[LOAD_STATE,:input]].each do |mode,method|
        check(begin_extra(ctx, mode-2))
        ranges.each { |offset,words| public_send(method,ctx,offset*4,words*4) }
        check(finish(ctx))
      end
    end

    def self.read_state(arena, ranges)
      ranges.map { |offset,words| arena[offset*4,words*4] }
    end

    def self.write_state(arena, ranges, data)
      ranges.each_with_index do |(offset,words),i|
        arena[offset*4,words*4] = data ? data.fetch(i) : "\0" * (words*4)
      end
    end

    class TransferArena
      attr_reader :bytesize

      def initialize(ctx, ranges)
        @ctx = ctx
        spans = []
        ranges.sort.each do |start, length|
          finish = start + length
          if spans.empty? || start > spans.last.last
            spans << [start, finish]
          else
            spans.last[1] = [spans.last.last, finish].max
          end
        end
        bytes = spans.map { |start, finish| [4*start, 4*(finish-start)] }
        @bytesize = bytes.sum(&:last)
        Compute.check(Compute.compact_staging(ctx, bytes.flatten.pack('Q*'), bytes.size))
      end

      def [](offset, length) = pointer(offset,length)[0,length]

      def []=(offset, length, value)
        pointer(offset,length)[0,length] = value
      end

      # Validate the entire transfer span before a native producer writes into it.
      def pointer(offset, length)
        Compute.transfer_address(@ctx, offset, length)
      end
    end

    def self.check(status)
      raise "Vulkan returned #{status}" unless status.zero?
    end

    # RADV accepts an arena up to the 32-bit storage buffer range. The AMD
    # driver for Windows (26.11.2, RX 7900 XTX) reports a maxBufferSize of
    # 2 GiB. It allocates larger buffers, but with arenas above 2 GiB the
    # shaders returned wrong results or hung the GPU. Layer groups split
    # until each arena fits this limit.
    MAX_ARENA_BYTES = Integer(ENV.fetch('CITRON_MAX_ARENA_BYTES', Gem.win_platform? ? 0x8000_0000 : 0xffff_ffff))

    def self.open(bytes, shader, parent: nil, gpu_index: nil, profile_decode: false, host_table_bytes: 0, shared_buffers: 0, workspace_bytes: 0, lifetime: nil)
      raise RangeError, "arena size #{bytes} is outside 1..#{MAX_ARENA_BYTES} bytes" unless bytes.between?(1, MAX_ARENA_BYTES)
      handle = create(bytes, File.binread(shader), parent, profile_decode ? 1 : 0, host_table_bytes, shared_buffers, workspace_bytes, gpu_index)
      lifetime&.defer { free(handle) }
      begin
        yield handle, mapped(handle)
      ensure
        free(handle) unless lifetime
      end
    end
  end
end
