require 'digest'
require 'etc'
require_relative 'native'

module Citron
  # Images encoded with the model's mmproj. In a prompt, each image token has
  # a negative ID that is unique per image and token, so that prompt reuse
  # compares images by content. The model sees <|image_pad|> in their place.
  class Images
    TOKEN = 248056 # <|image_pad|>
    SPAN = 1 << 16 # the most tokens one image may have
    Image = Struct.new(:index, :embeddings, :positions, :n_pos, :count)

    def self.image?(id) = id.negative?
    def self.plain(ids) = ids.map { |id| id.negative? ? TOKEN : id }

    def initialize(mmproj, vocab, width, threads: Etc.nprocessors, budget: 1024**3)
      @handle = Vision.native_open(mmproj, vocab, width, threads)
      @width, @budget = width, budget
      @by_digest, @by_index = {}, {}
      @next = 0
      @lock = Mutex.new
    end

    def close
      Vision.close(@handle) if @handle
      @handle = nil
    end

    # The token IDs that stand for an image, encoding it unless it is known.
    def ids(bytes)
      image = @lock.synchronize do
        digest = Digest::SHA256.digest(bytes)
        @by_digest[digest] ||= begin
          embeddings, positions, n_pos, = Vision.encode(@handle, bytes)
          count = embeddings.bytesize / (@width*4)
          raise ArgumentError, 'image has too many tokens' if count >= SPAN
          image = Image.new(@next, embeddings, positions.unpack('L*').each_slice(3).to_a, n_pos, count)
          @next += 1
          @by_index[image.index] = image
          evict
          image
        end
      end
      Array.new(image.count) { |i| -(1 + image.index*SPAN + i) }
    end

    def fetch(id)
      n = -id - 1
      image = @by_index.fetch(n / SPAN) { raise KeyError, 'image is no longer cached' }
      [image, n % SPAN]
    end

    # The embedding row of one image token.
    def row(id)
      image, i = fetch(id)
      image.embeddings.byteslice(i*@width*4, @width*4)
    end

    # The images a token history references, for a session file: index, digest,
    # embeddings, rotary offsets and count per image, so a restore rebuilds them
    # without re-encoding (D3: prepared embeddings live in the session file).
    def save_entries(tokens)
      indexes = tokens.select(&:negative?).map { |id| (-id - 1) / SPAN }.uniq
      return [] if indexes.empty?
      by_index, digests = @lock.synchronize do
        [indexes.to_h { |index| [index, @by_index.fetch(index)] },
         @by_digest.to_h { |digest, image| [image.index, digest] }]
      end
      indexes.map do |index|
        image = by_index.fetch(index)
        {index: index, digest: digests[index], embeddings: image.embeddings,
         positions: image.positions.flatten.pack('L*'), n_pos: image.n_pos, count: image.count}
      end
    end

    # Rebuild images from a session file so restored token histories resolve:
    # rotary positions replay from the stored offsets, embeddings come verbatim.
    def restore(entries)
      @lock.synchronize do
        entries.each do |entry|
          image = Image.new(entry[:index], entry[:embeddings],
                            entry[:positions].unpack('L*').each_slice(3).to_a, entry[:n_pos], entry[:count])
          @by_index[image.index] = image
          @by_digest[entry[:digest]] = image if entry[:digest]
        end
        @next = [ @next, entries.map { |entry| entry[:index] }.max + 1 ].max unless entries.empty?
      end
      nil
    end

    private

    def evict
      while @by_index.size > 1 && @by_index.sum { |_,image| image.embeddings.bytesize } > @budget
        index, = @by_index.first
        @by_index.delete(index)
        @by_digest.delete_if { |_,image| image.index == index }
      end
    end
  end

  # Rotary positions of the tokens in a sequence. Text advances one position
  # per token with t == h == w. An image starts at the next position, gives
  # its tokens (t, h, w) offsets from there, and advances by its n_pos.
  class RotaryPositions
    WORDS = 5 # per slot: t, h, w, then the next position and the image base after it

    attr_reader :ids

    def initialize(images = nil)
      @images = images
      @table = +''.b
      @ids = []
    end

    def size = @ids.size

    # In place: a verification round drops a few rows from a table that grows
    # with the context, which a copy of the rest would make O(context).
    def truncate(n)
      @table.bytesplice(n*WORDS*4..., '') if @table.bytesize > n*WORDS*4
      @ids.slice!(n..)
    end

    # Follow a token history, keeping the common prefix.
    def sync(tokens)
      n = 0
      n += 1 while n < size && n < tokens.size && @ids[n] == tokens[n]
      truncate(n)
      append(tokens.drop(n))
    end

    # Add tokens and return their words for the graph: per token its own
    # (t, h, w), then that of the first member of the four-key pool it ends.
    def append(ids)
      slot = size
      upcoming, base = slot.zero? ? [0,0] : @table.byteslice((slot-1)*WORDS*4+12,8).unpack('L2')
      return append_text(ids, slot, upcoming, base) unless ids.any?(&:negative?)
      ids.each do |id|
        if id.negative?
          raise ArgumentError, 'image tokens need an image encoder' unless @images
          image, i = @images.fetch(id)
          base = upcoming if i.zero?
          t, h, w = image.positions.fetch(i)
          triple = [base+t, base+h, base+w]
          upcoming = base+image.n_pos if i == image.count-1
        else
          triple = [upcoming]*3
          upcoming += 1
        end
        @table << (triple + [upcoming, base]).pack('L5')
      end
      @ids.concat(ids)
      words(slot, ids.size)
    end

    # Text only: each token's (t, h, w) is the next position, so the rows are
    # built from one range without the general path's per-token pack,
    # byteslice and unpack (about 90 ms for a 65,024-token prefill, now 60).
    def append_text(ids, slot, upcoming, base)
      return ''.b if ids.empty?
      n = ids.size
      t = (upcoming...upcoming+n).to_a
      @table << t.zip(t, t, t.map(&:succ), Array.new(n, base)).flatten!.pack('L*')
      @ids.concat(ids)
      # Per token: (u, u, u), then the first member of the pool it ends: three
      # tokens earlier, from the table when that falls before this chunk.
      first = t.each_with_index.map do |u, j|
        s = slot + j
        next [u, u, u] unless s % 4 == 3
        j >= 3 ? [u-3, u-3, u-3] : triple(s-3)
      end
      t.zip(first).flat_map { |u, f| [u, u, u, *f] }.pack('L*')
    end

    def words(slot, count)
      (slot...slot+count).map do |s|
        own = triple(s)
        own + (s % 4 == 3 ? triple(s-3) : own)
      end.flatten.pack('L*')
    end

    private

    def triple(slot) = @table.byteslice(slot*WORDS*4, 12).unpack('L3')
  end
end
