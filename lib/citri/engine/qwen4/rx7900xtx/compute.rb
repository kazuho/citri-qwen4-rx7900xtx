require_relative 'base'
require_relative 'native'

class Citri::Engine::Qwen4::RX7900XTX
  module Compute
    # The server owns these resources across requests. Release children before their device.
    class Lifetime
      def initialize = @cleanup = []
      def defer(&cleanup) = @cleanup << cleanup
      def close
        @cleanup.pop.call until @cleanup.empty?
      end
    end

    # Schedule modes: a kind (Kind, from compute.h) in the top 8 bits and a
    # subtype in the low 24.
    module Mode
      def self.of(kind, subtype = 0) = kind << 24 | subtype

      # 2^n rows; one row is the decode schedule.
      def self.prefill(rows) = of(Kind::PREFILL, exponent(rows))
      def self.inject(rows) = of(Kind::INJECT, exponent(rows))

      def self.verify(rows)
        return DECODE if rows == 1
        raise ArgumentError, "verification takes 2 to 8 rows, not #{rows}" unless rows.between?(2, 8)
        of(Kind::VERIFY, rows)
      end

      def self.commit(rows)
        raise ArgumentError, "commits take 1 to 8 rows, not #{rows}" unless rows.between?(1, 8)
        of(Kind::COMMIT, rows)
      end

      def self.exponent(rows)
        n = rows.bit_length - 1
        unless rows.positive? && rows == 1 << n && n < SUBTYPES
          raise ArgumentError, "expected a power of two up to #{1 << (SUBTYPES-1)} rows, not #{rows}"
        end
        n
      end

      DECODE = of(Kind::PREFILL)
      SAVE = of(Kind::SAVE)
      RESTORE = of(Kind::RESTORE)
      FEATURES = of(Kind::FEATURES)
      # Host checkpoints use compact staging. Absolute-position target KV stays on the GPU.
      STATE_OUT = of(Kind::STATE_OUT)
      STATE_IN = of(Kind::STATE_IN)
      NONE = of(Kind::NONE)
    end

    def self.record_state_transfers(ctx, ranges)
      [[Mode::STATE_OUT,:output],[Mode::STATE_IN,:input]].each do |mode,method|
        check(begin_extra(ctx, mode))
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

    # VK_ERROR_OUT_OF_DEVICE_MEMORY: the arenas exceed the VRAM budget.
    OUT_OF_DEVICE_MEMORY = -2

    def self.check(status)
      raise 'GPU memory is full: lower --context-size or pass --disable-draft' if status == OUT_OF_DEVICE_MEMORY
      raise "Vulkan returned #{status}" unless status.zero?
    end

    def self.open(bytes, shader, parent: nil, gpu_index: nil, profile_decode: false, host_table_bytes: 0, shared_buffers: 0, workspace_bytes: 0, lifetime: nil)
      raise RangeError unless bytes.between?(1, 2**32 - 1)
      handle = create(bytes, File.binread(shader), parent, profile_decode ? 1 : 0, host_table_bytes, shared_buffers, workspace_bytes, gpu_index)
      lifetime&.defer { free(handle) }
      begin
        yield handle, mapped(handle)
      ensure
        free(handle) unless lifetime
      end
    end

    # The sparse page the driver reports (0 without sparse support), probed
    # once with a scratch context: build-time section layouts must align to
    # what allocate_local validates, not to an assumed 4 KiB (RADV reports
    # 64 KiB on Mesa 26.x/RDNA3).
    def self.sparse_page(shader = File.join(ROOT, 'build/prepare.spv'), gpu_index: nil)
      (@sparse_pages ||= {})[gpu_index] ||= open(1 << 20, shader, gpu_index: gpu_index) { |ctx, _| region_alignment(ctx) }
    end
  end
end
