require 'json'
require 'securerandom'
require 'digest/sha2'
require 'uri'
require 'webrick'
require_relative '../citron'
require_relative 'chat'
require_relative 'prompt_cache'

module Citron
  class Server
    class Timings
      attr_reader :predicted_n
      # Called with llama.cpp's prompt_progress fields during prefill.
      attr_accessor :on_progress

      def start_prompt(fresh, cached)
        @prompt_n, @cache_n = fresh, cached
        @predicted_n = 0
        @start = clock
        @processed = cached
        report_progress
      end

      def advance_prompt(n)
        @processed += n
        report_progress
      end

      def finish_prompt
        @decode_start = clock
        @processed = @cache_n + @prompt_n
        report_progress
      end

      private def report_progress
        @on_progress&.call(total: @cache_n + @prompt_n, cache: @cache_n, processed: @processed,
                           time_ms: (clock - @start).round)
      end

      def record_token
        @predicted_n += 1
        @last_token = clock
      end

      def to_h
        prompt_ms = @prompt_n.positive? ? @decode_start - @start : 0.0
        steps = [@predicted_n - 1, 0].max
        decode_ms = steps.positive? ? @last_token - @decode_start : 0.0
        {cache_n: @cache_n, prompt_n: @prompt_n, prompt_ms: prompt_ms,
         prompt_per_token_ms: @prompt_n.positive? ? prompt_ms / @prompt_n : 0.0,
         prompt_per_second: prompt_ms.positive? ? 1000 * @prompt_n / prompt_ms : 0.0,
         predicted_n: @predicted_n, predicted_ms: decode_ms,
         predicted_per_token_ms: steps.positive? ? decode_ms / steps : 0.0,
         predicted_per_second: decode_ms.positive? ? 1000 * steps / decode_ms : 0.0}
      end

      private def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)
    end

    # Token pieces can split a UTF-8 character or a requested stop sequence.
    # Hold the unfinished suffix until the next token or end of generation.
    class Output
      def initialize(stops, &emit)
        @stops, @emit = stops, emit
        @decoder = Encoding::Converter.new('UTF-8', 'UTF-16LE', invalid: :replace, undef: :replace)
        @pending = +''
      end

      def write(bytes)
        @pending << @decoder.convert(bytes).encode('UTF-8')
        if (at = @stops.filter_map { |s| @pending.index(s) }.min)
          @emit.call(@pending[0,at]) if at.positive?
          return false
        end
        keep = @stops.map do |s|
          [s.size-1, @pending.size].min.downto(1).find { |n| @pending.end_with?(s[0,n]) } || 0
        end.max || 0
        n = @pending.size - keep
        @emit.call(@pending.slice!(0,n)) if n.positive?
        true
      end

      def finish
        @pending << @decoder.finish.encode('UTF-8')
        @emit.call(@pending) unless @pending.empty?
      end
    end

    UI_DIRS = %w[deps/llama.cpp/ui/apps/chat/dist build/citron-ui/dist].map { |p| File.expand_path("../../#{p}", __dir__) }.freeze
    SAMPLE_FIELDS = %w[temperature reasoning_temperature top_k top_p min_p presence_penalty repetition_penalty].freeze

    def self.listen(path, host: '127.0.0.1', port: 8080, **options)
      # API-only serving is supported; the bundled UI is used only when built.
      ui = UI_DIRS.find { |dir| File.file?(File.join(dir, 'index.html')) }
      app = new(path, **options)
      server = app.http(host, port, ui)
      yield server if block_given?
      url_host = host.include?(':') ? "[#{host}]" : host
      warn "Citron chat UI at http://#{url_host}:#{port}/" if ui
      server.start
    ensure
      app&.close
    end

    def initialize(path, context_size:, draft: nil, looped: nil, langfix: false, gpu_index: nil, cache_sessions: 4, cache_ram: 8192,
                   cache_storage: :ram, mmproj: nil, slot_save_path: nil,
                   reasoning: Sampling::DEFAULT_EFFORT, seed: draft ? 42 : 1, max_output_tokens: nil, model_id: nil, **sampling_options)
      @reasoning, @seed, @max_output_tokens = reasoning, seed, max_output_tokens
      @sampling_options = sampling_options
      @defaults = Sampling.new(reasoning: reasoning, draft: draft, **sampling_options)
      @model = GGUF.new(path)
      @capacity = context_size
      Generation.validate_model(@model, @capacity)
      @name = model_id || @model.metadata.fetch('general.name', File.basename(path, '.gguf'))
      raise ArgumentError, 'model id must not be empty' if @name.to_s.empty?
      @draft, @gpu_index = draft, gpu_index
      @slot_save_path = slot_save_path && File.expand_path(slot_save_path)
      @vocab = Vocab.open(path)
      @end_thinking = Vocab.tokens(@vocab, '</think>').fetch(0)
      # Longest first, the order in which llama.cpp matches them.
      @specials = Vocab.specials(@vocab).sort_by { |_, text, _| -text.bytesize }
      @tool_start, @tool_end = %w[<tool_call> </tool_call>].map { |s| Vocab.tokens(@vocab,s).fetch(0) }
      @images = Images.new(mmproj,@vocab,@model.metadata.fetch('qwen4exp.embedding_length')) if mmproj
      @cache = PromptCache.new(@model,@vocab,@capacity,draft:draft,looped:looped,langfix:langfix,gpu_index:gpu_index,sessions:cache_sessions,ram_mib:cache_ram,
                               storage:cache_storage,images:@images)
      @slot = Mutex.new
      @created = Time.now.to_i
      @last_tokens = 0
      @fingerprint = Digest::SHA256.hexdigest([@name, @model.path, @capacity, @draft.to_s].join("\0"))[0, 12]
    end

    def close
      @cache.close
      @images&.close
      Vocab.close(@vocab)
    end

    def http(host, port, ui)
      options = {BindAddress: host, Port: port, AccessLog: [],
        DirectoryIndex: ['index.html'], MimeTypes: WEBrick::HTTPUtils::DefaultMimeTypes.merge(
          'webmanifest'=>'application/manifest+json', 'mjs'=>'application/javascript', 'wasm'=>'application/wasm')}
      options[:DocumentRoot] = ui if ui
      server = WEBrick::HTTPServer.new(**options)
      %w[/v1 /props /slots /health /tools].each do |prefix|
        server.mount_proc(prefix) { |req,res| handle(req,res) }
      end
      server
    end

    def handle(req, res)
      res['Content-Type'] = 'application/json'
      route = req.path
      method = req.request_method
      model = {id: @name, object: 'model', created: @created, owned_by: 'citron'}
      result = case route
               when '/health' then {status: 'ok'}
               when '/props' then properties
               when '/tools' then []
               when '/slots' then [{id: 0, is_processing: @slot.locked?, n_ctx: @capacity}]
               when '/slots/0'
                 return error(res, 405, 'Use POST') unless method == 'POST'
                 return slot_action(req, res)
               when '/v1/status' then status
               when '/v1/load'
                 return error(res, 405, 'Use POST') unless method == 'POST'
                 return load_model(res)
               when '/v1/unload'
                 return error(res, 405, 'Use POST') unless method == 'POST'
                 return unload_model(req, res)
               when '/v1/models' then {object: 'list', data: [model]}
               when "/v1/models/#{@name}" then model
               when '/v1/chat/completions', '/v1/completions'
                 return error(res, 405, 'Use POST') unless method == 'POST'
                 return error(res, 415, 'Expected application/json') unless req['content-type'].to_s.split(';').first == 'application/json'
                 data = JSON.parse(req.body.to_s)
                 raise ArgumentError, 'expected a JSON object' unless data.is_a?(Hash)
                 return error(res, 404, 'Unknown model', 'model_not_found') if data['model'] && data['model'] != @name
                 return completion(res, data, route == '/v1/chat/completions', req['x-conversation-id'])
               else return error(res, 404, 'Unknown endpoint')
               end
      return error(res, 405, 'Use GET') unless %w[GET HEAD].include?(method)
      res.body = JSON.generate(result)
    rescue JSON::ParserError
      error(res, 400, 'Invalid JSON')
    rescue ArgumentError => e
      error(res, 400, e.message)
    rescue StandardError => e
      warn "citron: #{e.full_message}"
      error(res, 500, 'Inference failed')
    end

    private

    def status
      {status: 'ok', started: @created, model: @name, loaded: @cache.loaded?, live_tokens: @last_tokens,
       fingerprint: @fingerprint, context_size: @capacity, draft: !@draft.nil?}
    end

    def query_parameters(req)
      raw = req.respond_to?(:query_string) ? req.query_string.to_s : ''
      return URI.decode_www_form(raw).to_h unless raw.empty?
      query = req.respond_to?(:query) ? req.query : nil
      query.respond_to?(:to_h) ? query.to_h : {}
    end

    def load_model(res)
      @slot.synchronize { @cache.load(sampling: @defaults) }
      res.body = JSON.generate(status: 'loaded', loaded: @cache.loaded?)
    end

    # vram-mux's slot protocol: POST /slots/0?action=save|restore with a
    # basename in the body. The response uses llama.cpp's count field names so
    # the arbiter's existing save/restore accounting works unchanged.
    def slot_action(req, res)
      data = req.body.to_s.empty? ? {} : JSON.parse(req.body.to_s)
      raise ArgumentError, 'expected a JSON object' unless data.is_a?(Hash)
      return error(res, 404, 'Unknown model', 'model_not_found') if data['model'] && data['model'] != @name
      action = query_parameters(req)['action'] || data['action']
      raise ArgumentError, 'action must be save or restore' unless %w[save restore].include?(action)
      filename = data['filename']
      raise ArgumentError, 'filename is required' unless filename.is_a?(String) && !filename.empty?
      raise ArgumentError, 'filename must be a basename' unless File.basename(filename) == filename && !%w[. ..].include?(filename)
      raise ArgumentError, 'slot save path is not configured' unless @slot_save_path
      path = File.join(@slot_save_path, filename)
      return error(res, 404, 'session file not found') if action == 'restore' && !File.file?(path)
      @slot.synchronize do
        return error(res, 503, 'model is not loaded') unless @cache.loaded?
        if action == 'save'
          tokens, bytes = @cache.save_session(path, fingerprint: @fingerprint)
          @last_tokens = tokens
          res.body = JSON.generate(n_saved: tokens, n_written: bytes, filename: filename)
        else
          tokens, bytes = @cache.restore_session(path, fingerprint: @fingerprint)
          @last_tokens = tokens
          res.body = JSON.generate(n_restored: tokens, n_read: bytes, filename: filename)
        end
      end
    rescue JSON::ParserError
      error(res, 400, 'Invalid JSON')
    rescue ArgumentError => e
      error(res, 400, e.message)
    end

    def unload_model(req, res)
      raw = query_parameters(req)['wait']
      wait = raw.nil? ? 0.0 : Float(raw)
      raise ArgumentError, 'wait must be a nonnegative number of seconds' unless wait.finite? && wait >= 0 && wait <= 3600
      deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + wait
      until @slot.try_lock
        if Process.clock_gettime(Process::CLOCK_MONOTONIC) >= deadline
          return error(res, 409, 'a turn is running; unload did not drain')
        end
        sleep 0.05
      end
      begin
        @cache.close
        @last_tokens = 0
      ensure
        @slot.unlock
      end
      res.body = JSON.generate(status: 'unloaded', loaded: @cache.loaded?)
    end

    def properties
      {role: 'model', model_alias: @name, model_path: File.basename(@model.path), total_slots: 1,
       loaded: @cache.loaded?, fingerprint: @fingerprint,
       modalities: {vision: false, audio: false, video: false},
       chat_template: @model.metadata['tokenizer.chat_template'],
       chat_template_caps: {reasoning_effort_levels: Sampling::EFFORTS},
       default_generation_settings: {n_ctx: @capacity, params: {reasoning_effort: @reasoning, seed: @seed || -1,
         n_predict: @max_output_tokens || -1, temperature: @defaults.temperature, reasoning_temperature: @defaults.reasoning_temperature,
         top_k: @defaults.top_k, top_p: @defaults.top_p, min_p: @defaults.min_p,
         presence_penalty: @defaults.presence_penalty, repeat_penalty: @defaults.repetition_penalty}}}
    end

    def error(res, status, message, code = nil)
      res.status = status
      res.body = JSON.generate(error: {message: message, type: status == 500 ? 'server_error' : 'invalid_request_error', code: code})
    end

    def completion(res, data, chat, conversation_id)
      raise ArgumentError, 'only one choice is supported' unless data.fetch('n',1) == 1
      if data['logprobs'] || (data['logit_bias'] && data['logit_bias'] != {}) || data['echo'] || data['suffix']
        raise ArgumentError, 'log probabilities, logit bias, echo and suffix are unsupported'
      end
      if data['continue_final_message'] || data['add_generation_prompt'] == false
        raise ArgumentError, 'continuing a partial assistant message is unsupported'
      end
      raise ArgumentError, 'only text output is supported' if data['response_format'] && data['response_format'] != {'type'=>'text'}
      raise ArgumentError, 'frequency_penalty is unsupported' unless data.fetch('frequency_penalty',0) == 0
      stream = data.fetch('stream',false)
      raise ArgumentError, 'stream must be boolean' unless [true,false].include?(stream)
      live_timings = data.fetch('timings_per_token', false)
      raise ArgumentError, 'timings_per_token must be boolean' unless [true,false].include?(live_timings)
      progress = data.fetch('return_progress', false)
      raise ArgumentError, 'return_progress must be boolean' unless [true,false].include?(progress)
      options = data.slice(*SAMPLE_FIELDS).transform_keys(&:to_sym)
      options[:repetition_penalty] ||= data['repeat_penalty'] if data.key?('repeat_penalty')
      raise ArgumentError, 'sampling parameters must be numeric' unless options.values.all? { |v| v.is_a?(Numeric) }
      raise ArgumentError, 'top_k must be an integer' if options.key?(:top_k) && !options[:top_k].is_a?(Integer)
      if chat
        kwargs = data.fetch('chat_template_kwargs', {})
        raise ArgumentError, 'expected a chat_template_kwargs object' unless kwargs.is_a?(Hash)
        effort = @reasoning
        effort = kwargs['enable_thinking'] ? 'high' : 'off' if kwargs.key?('enable_thinking')
        effort = data['reasoning_effort'] if data['reasoning_effort']
      end
      sampling = Sampling.new(reasoning: effort, draft: @draft, **@sampling_options.merge(options))
      conversation = Chat.new(data['messages'], data.fetch('tools',[]), data.fetch('tool_choice','auto')) if chat
      text = chat ? conversation.prompt(sampling) : data['prompt']
      raise ArgumentError, 'expected a nonempty text prompt' unless text.is_a?(String) && !text.empty?
      ids = chat ? Chat.tokens(@vocab, @specials, text) : Vocab.tokens(@vocab, text)
      ids = with_images(ids, conversation.images) if chat
      room = @capacity - ids.length
      raise ArgumentError, "prompt has #{ids.length} tokens with a context size of #{@capacity}" unless room.positive?
      pre_encode = data['n_predict'] == 0 && !data.key?('max_tokens') && !data.key?('max_completion_tokens')
      limit = data.fetch('max_completion_tokens') { data.fetch('max_tokens') { data.fetch('n_predict', @max_output_tokens || room) } }
      limit = room if limit == -1 && !data.key?('max_completion_tokens')
      raise ArgumentError, 'expected a positive integer token limit' unless pre_encode || (limit.is_a?(Integer) && limit.positive?)
      limit = [room, limit].min
      # Without --seed or a seed in the request, each request samples with its own.
      seed = data.fetch('seed') { @seed || SecureRandom.random_number(1 << 31) }
      raise ArgumentError, 'seed must be an integer' unless seed.is_a?(Integer)
      stops = data['stop'] || []
      stops = [stops] if stops.is_a?(String)
      raise ArgumentError, 'stop expects up to four nonempty strings' unless stops.is_a?(Array) && stops.size <= 4 && stops.all? { |s| s.is_a?(String) && !s.empty? }
      stream_options = data.fetch('stream_options', {})
      raise ArgumentError, 'expected an object for stream_options' unless stream_options.is_a?(Hash)

      base = {id: "#{chat ? 'chatcmpl' : 'cmpl'}-#{SecureRandom.hex(12)}", model: @name, created: Time.now.to_i,
              object: chat ? (stream ? 'chat.completion.chunk' : 'chat.completion') : 'text_completion'}
      cache_key = data.fetch('prompt_cache_key',conversation_id)
      raise ArgumentError, 'prompt_cache_key must be a string' unless cache_key.nil? || cache_key.is_a?(String)
      reuse = data.fetch('cache_prompt',true)
      raise ArgumentError, 'cache_prompt must be boolean' unless [true,false].include?(reuse)
      timings = Timings.new
      generate = proc do |&emit|
        @slot.synchronize do
          reason, usage = run_completion(timings, ids, limit, seed, sampling, stops, conversation, chat && effort != 'off', reuse, cache_key, &emit)
          stats = timings.to_h
          @last_tokens = stats[:cache_n] + stats[:prompt_n] + stats[:predicted_n]
          warn format("citron %s: prefill %d tokens (%.2f tok/s), %d cached; decode %d tokens (%.2f tok/s)",
                      base[:id], stats[:prompt_n], stats[:prompt_per_second], stats[:cache_n],
                      stats[:predicted_n], stats[:predicted_per_second])
          [reason, usage, stats]
        end
      end
      if stream
        stream_response(res, base, chat, stream_options['include_usage'], live_timings && timings, generate,
                        progress && timings)
      else
        complete_response(res, base, chat, generate)
      end
    end

    def stream_response(res, base, chat, include_usage, live_timings, generate, progress = nil)
      res['Content-Type'] = 'text/event-stream'
      res['Cache-Control'] = 'no-cache'
      res.chunked = true
      res.body = proc do |socket|
        send_event = ->(obj) { socket.write("data: #{JSON.generate(obj)}\n\n") }
        chunk = lambda do |field, value, finish, stats = nil|
          choice = chat ? {delta: field ? {field=>value} : {}} : {text: value || ''}
          event = base.merge(choices: [choice.merge(index: 0, finish_reason: finish)])
          event[:timings] = stats if stats
          send_event.call(event)
        end
        chunk.call(:role, 'assistant', nil) if chat
        # With return_progress, report prefill progress as llama-server does.
        if progress
          progress.on_progress = lambda do |fields|
            choice = chat ? {delta: {}} : {text: ''}
            send_event.call(base.merge(choices: [choice.merge(index: 0, finish_reason: nil)], prompt_progress: fields))
          end
        end
        reason, usage, stats = generate.call { |field,value| chunk.call(field, value, nil, live_timings && live_timings.to_h) }
        chunk.call(nil,nil,reason,stats)
        send_event.call(base.merge(choices: [], usage: usage, timings: stats)) if include_usage
        socket.write("data: [DONE]\n\n")
      rescue Errno::EPIPE, Errno::ECONNRESET, IOError
        # Closing the browser stream unwinds the active GPU request.
      rescue StandardError => e
        warn "citron: #{e.full_message}"
        send_event.call(error: {type: 'server_error', message: 'Inference failed'})
        socket.write("data: [DONE]\n\n")
      end
    end

    def complete_response(res, base, chat, generate)
      message = {role: 'assistant', content: +''}
      reason, usage, stats = generate.call do |field,value|
        if field == :tool_calls
          (message[field] ||= []).concat(value.map { |call| call.reject { |key,_| key == :index } })
        else
          (message[field] ||= +'') << value
        end
      end
      message[:content] = nil if message[:tool_calls] && message[:content].empty?
      choice = chat ? {message: message} : {text: message[:content]}
      res.body = JSON.generate(base.merge(choices: [choice.merge(index: 0, finish_reason: reason)], usage: usage, timings: stats))
    end

    # Each <|image_pad|> of an image part becomes that image's tokens.
    def with_images(ids, images)
      return ids if images.empty?
      raise ArgumentError, 'images need a server started with --mmproj' unless @images
      raise ArgumentError, 'image markers do not match the images' unless ids.count(Images::TOKEN) == images.size
      expanded = images.map { |bytes| @images.ids(bytes) }
      ids.flat_map { |id| id == Images::TOKEN ? expanded.shift : id }
    end

    def run_completion(timings, ids, limit, seed, sampling, stops, conversation, thinking, reuse, cache_key)
      field = thinking ? :reasoning_content : :content
      emit = proc { |s| yield field,s }
      output = Output.new(stops, &emit)
      call_bytes = nil
      calls = 0
      reason = catch(:stop) do
        @cache.generate(ids, limit, sampling: sampling, seed: seed, reuse: reuse, key: cache_key, timings: timings) do |id|
          timings.record_token
          if call_bytes && id == @tool_end
            body = call_bytes.force_encoding('UTF-8').scrub
            if (call = conversation.parse_call(body))
              yield :tool_calls, [call.merge(index: calls)]
              calls += 1
            else
              throw :stop, 'stop' unless output.write("<tool_call>#{body}</tool_call>")
            end
            call_bytes = nil
          elsif call_bytes
            call_bytes << Vocab.piece(@vocab,id)
          elsif id == @tool_start && !thinking && conversation && !conversation.tools.empty?
            output.finish
            output = Output.new(stops, &emit)
            call_bytes = +''.b
          elsif thinking && id == @end_thinking
            output.finish
            field = :content
            thinking = false
            output = Output.new(stops, &emit)
          else
            throw :stop, 'stop' unless output.write(Vocab.piece(@vocab,id))
          end
        end
        throw :stop, 'stop' if call_bytes && !output.write('<tool_call>'.b + call_bytes)
        output.finish
        if timings.predicted_n == limit
          'length'
        elsif calls.positive?
          'tool_calls'
        else
          'stop'
        end
      end
      [reason, {prompt_tokens: ids.size, prompt_tokens_details: {cached_tokens: @cache.cached_tokens},
                completion_tokens: timings.predicted_n, total_tokens: ids.size + timings.predicted_n}]
    end
  end
end
