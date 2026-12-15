**MacOS port is available in the [macOS](https://github.com/kazuho/citron/tree/macOS#readme) branch.**

# Citron

Citron is a Ruby inference engine designed for long contexts and agentic work on a single Radeon RX 7900 XTX. It targets Qwen4-35B-A3B in the GSQ-RCO-IQ3_XXS quantization and defaults to a **256K-token context** (262,144 tokens shared by the prompt and response).

At commit `96819db`, Citron achieved the following throughput (tokens/s) with 65,024-token prompts in its default 256K window.

| Workload | Prefill | Decode | Prefill (DFlash2) | Decode (DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| English | 4,556.2 | 180.27 | 4,558.2 | 234.54 |
| Python | 4,554.2 | 176.85 | 4,542.9 | 303.25 |

[Benchmark details, near-full-window results, comparisons with llama.cpp and Strata, and reproduction commands](benchmark.md)

## Build

Install Ruby and its development headers, Rake, CMake, GNU Make, C and C++ compilers with OpenMP, Vulkan headers and loader, `glslc`, SPIR-V Tools, Git LFS, and `unzip`. The chat UI also requires the Ruby `webrick` gem.

From the checkout, build Citron with the following commands:

```sh
git submodule update --init
rake
```

To build and run on Windows, see [Windows](#windows).

Download the GSQ-RCO model files from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) and save with the names below:

| Download | Save as |
| --- | --- |
| [IQ3_XXS model (15.5 GB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` |
| [Shared Q8_0 n-gram table (21.8 GB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` |

Citron also supports [Unsloth's UD-IQ4_XS or UD-Q4_K_M files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).

Set `model` to the path of the first shard. Citron finds the second shard in the same directory.

```sh
model=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
```

### Optional DFlash2 Drafter

For speculative decoding, download gufo-org’s BF16 GGUF conversion of RadixArk’s Qwen4-35B-A3B drafter. [Download the BF16 GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/resolve/66d7eb473e4a26ce6331e7cf78a2551b439e341a/Qwen4-35B-A3B-DFlash2-BF16.gguf) · [Original RadixArk checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

From the download directory, use llama.cpp’s `llama-quantize` to convert the drafter to Q8_0 while keeping its selector tables in BF16.

```sh
draft_gguf="$PWD/Qwen4-35B-A3B-DFlash2-Q8_0.gguf"
llama-quantize --tensor-type 'selector_.*=bf16' Qwen4-35B-A3B-DFlash2-BF16.gguf "$draft_gguf" q8_0
```

Add `--draft "$draft_gguf"` to either Citron command below to enable DFlash2.

### Optional three-pass adapter

Download Jason Titus’s [three-pass adapter](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/1574631bdf25566d969a65292cc41234da4228c8/mlx/default_t3/loop_adapter_mlx.safetensors) and pass its path with `--looped /path/to/loop_adapter_mlx.safetensors`. Add `--draft "$draft_gguf"` to use DFlash2 with the three-pass target.

## Using Citron

Start the OpenAI-compatible endpoint at `http://127.0.0.1:8080/v1`.

```sh
bin/citron --listen --model "$model"
```

Use that base URL in your client. Get the model ID from `GET /v1/models` and send messages to `POST /v1/chat/completions`. For browser access, open the [bundled chat UI](http://127.0.0.1:8080/).

To listen on another port, use `--listen 9000`. A port alone binds to loopback. Use `--listen HOST:PORT` to choose an address. The API accepts requests without authentication.

Reasoning defaults to `high`. Use `--reasoning off|low|high|xhigh` to change it. Both decoders use the [sampling defaults recommended by Unsloth](https://unsloth.ai/docs/jp/moderu/qwen4), including temperature 1.0 with reasoning on and 0.7 with reasoning off. See `bin/citron --help` for all options.

### Fixing Language Mixtures

Use `--langfix` to reduce unintended language switching in the answer. Citron skips the correction inside `<think>…</think>`. [Qwen4 LangFix](https://github.com/yi-sudo/qwen4-langfix)

### Raising the Reasoning Temperature
[@raspy135 reported](https://x.com/raspy135/status/2129447779777015836) that a higher temperature during reasoning improved Qwen4’s scores on GPQA Diamond and AIME 2024. Try `--reasoning-temperature 0.9 --temperature 0.6`.

### Command-line Mode

Without `--listen`, Citron reads a prompt from stdin and writes its response to stdout.

```sh
echo 'What is the purpose of HTTP caching?' | bin/citron --model "$model"
```

## Windows

Citron builds and runs natively on Windows with RubyInstaller, its MSYS2 toolchain and the AMD Adrenalin driver. The port was tested on Windows 10 (build 19044) with RubyInstaller 3.4.13, MSYS2 GCC 16.2 and Adrenalin 26.11.2 on an RX 7900 XTX that also drove the desktop.

### Requirements

- [RubyInstaller](https://rubyinstaller.org/) 3.x with Devkit (x64, UCRT). The extension must be built by the MSYS2 GCC that RubyInstaller uses.
- An Adrenalin driver with Vulkan 1.3 and `VK_KHR_cooperative_matrix`.
- Resizable BAR (Smart Access Memory). Citron allocates its arenas from a memory type that is both `DEVICE_LOCAL` and `HOST_VISIBLE`. In `vulkaninfo`, that memory type must be on the VRAM heap of about 24 GiB.
- Git with Git LFS.

Install the build tools into the MSYS2 of RubyInstaller, then the chat UI gem:

```powershell
ridk install 2 3
ridk exec pacman -S --needed --noconfirm mingw-w64-ucrt-x86_64-libgomp mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja mingw-w64-ucrt-x86_64-vulkan-headers mingw-w64-ucrt-x86_64-vulkan-loader mingw-w64-ucrt-x86_64-shaderc mingw-w64-ucrt-x86_64-spirv-tools make unzip
gem install webrick
```

### Build

From the checkout, run the same commands as on Linux:

```powershell
git submodule update --init
rake
```

`rake` puts the MSYS2 tools first on `PATH`, as `ridk enable` does, so it also works from PowerShell or cmd.

### Running

Windows ignores the `#!` line, so start the scripts with `ruby`:

```powershell
$model = 'D:\models\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'
ruby bin\citron --listen --model $model
```

In command-line mode, Citron reads the prompt bytes from stdin. Windows PowerShell re-encodes text that it pipes to a program. In a test, it added a UTF-8 byte order mark and CR LF. Redirect the file through cmd instead:

```powershell
cmd /c "ruby bin\citron --model $model < prompt.txt"
```

Citron writes the response as UTF-8 with LF line endings, the same bytes as on Linux. In a console window, it holds back a character that two tokens split, so the console shows whole characters.

### Differences from Linux

- **Arena size.** The Windows driver reports a `maxBufferSize` of 2 GiB. Upstream allows arenas up to 4 GiB − 1 byte. On Windows, Citron splits layer groups until each arena fits in 2 GiB. This changes the layout only above about 557,056 tokens of context. To change the limit, set `CITRON_MAX_ARENA_BYTES`.
- **Video memory.** The card usually also drives the desktop, and other programs can use several GiB of VRAM. While Citron loads a layer group, it keeps two copies of that group's arena, at most 4 GiB extra.
- **Wave size.** The driver runs compute shaders as wave64 unless Citron requests wave32. The throughput figures in this README come from RADV on Linux.
- **Busy ports.** If another program already listens on the `--listen` port, Citron stops with `EADDRINUSE`.
- **Linux-only tools.** `bin/citron-bench`, `rake reference` and `rake hip` are not ported.

## Frequently Asked Questions

### Any plan to support other models or video cards?

No. But you can fork the repository and have an AI agent adjust the code.

Citron takes a minimalist approach. It is easy for the agents to vibe code support for new models or GLSL shaders optimized for each deployment.
