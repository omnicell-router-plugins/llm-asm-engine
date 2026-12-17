# Official llm.asm engine for OmniCellRouter

This optional API 3 `local-engine` package integrates
[alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm), pinned to
`1e322b3a3b0780cc1bc49f193e1e9db949b05888`. Version 0.2 replaces the
previous PTX fork integration completely.

## Native Linux serving

The official `00-engine` GPU engines load a **single GGUF directly** (Qwen4
uses the official two-file main + PLE-shard pair described below), including
its tokenizer. The source build produces static NASM/SASS executables, without
libc, libcuda, a CUDA toolkit, a Python inference server or a conversion venv.
Supported dispatch follows the upstream backend families:

| GGUF architecture | Executable |
| --- | --- |
| `qwen3` | `asm-llm-gpu` |
| `qwen35`, `qwen35moe`, `qwen4exp` | `qwen35` |
| `qwen2`, `llama`, `qwen3moe` | `multi-arch` |

Qwen4 (`qwen4exp`) is the official flagship and the catalog lists nine verified
Unsloth two-file quantizations: `UD-IQ4_XS`, `UD-Q4_K_M`, `UD-Q5_K_S`,
`UD-Q5_K_M`, `UD-Q5_K_XL`, `UD-Q6_K`, `UD-Q6_K_XL`, `Q8_0` and `UD-Q8_K_XL`.
Each is a `...-00001-of-00002.gguf` main shard loaded in place plus a
`...-00002-of-00002.gguf` IQ4_NL (type 20) PLE table (11.5 GB) passed as
`--ple-gguf`. The pinned `qwen35` loader (`gg_parse_ple_mem`) accepts only
IQ4_NL for `per_layer_token_embd.weight`, and its `gemv_types` table rejects
IQ2/IQ3/IQ1 and IQ4 types in the main shard. `UD-IQ4_XS` and `UD-Q4_K_M`
therefore use their own matching IQ4_NL table; the larger quants (`UD-Q5_K_S`
and above) reuse the repository's canonical `UD-IQ4_XS` IQ4_NL table because
their own sidecars are Q5_1/Q8_0 and would be rejected. The plugin verifies
the PLE header (tensor name, IQ4_NL type and row width) before launch; if the
paired sidecar fails, it searches sibling folders under the same repository
directory for a verified IQ4_NL table. A single-file GGUF whose embedded PLE
tensor uses another quantization cannot satisfy the official loader.
Quantizations whose main shard uses IQ4_NL/IQ-family weight types
(`UD-Q4_K_S`, `UD-Q4_K_XL`, `UD-IQ4_NL`, `UD-IQ2_*`, `UD-Q2_K_XL`,
`UD-IQ3_*`, `UD-IQ1_*`) or BF16 are not listed, and neither are `MTP/`,
`engram/`, `mmproj` or imatrix files. The pinned `llm-asm` CLI facade rejects
any GGUF whose `split.count` is above 1 before it reaches a backend, so Qwen4
launches the official `asm-llm-server` directly (which spawns the pinned
`qwen35 --serve-abi … --ple-gguf` pair); the official README documents the
`UD-IQ4_XS + PLE` delivery with separate system-RAM requirements. Single-file
Qwen3.5 models store everything in one file.

Qwen3.6 is catalogued as ten verified single-file `unsloth/Qwen3.6-35B-A3B-GGUF`
K-quants (`UD-Q4_K_S`, `UD-Q4_K_M`, `UD-Q4_K_XL`, `UD-Q5_K_S`, `UD-Q5_K_M`,
`UD-Q5_K_XL`, `UD-Q6_K`, `UD-Q6_K_XL`, `Q8_0`, `UD-Q8_K_XL`). Its GGUF
`general.architecture` is `qwen35moe` (embedding 2048, 40 layers, head_dim 256,
256 experts / 8 active, SSM state 128) and every listed file's tensor types
fall inside the host gemv whitelist; `MXFP4_MOE` (file type 38 / type 39) and
`UD-IQ4_XS` (IQ3_S/IQ4_XS types) do not. Qwen3.6-27B / Qwen3.8-27B declare
`embedding_length` 5120, above the loader's 4096 cap. Qwen3.8-Flash-Next
(`general.architecture = qwen4exp`) is not runnable by the pinned `qwen35`
loader: its PLE metadata arrays (`ple.head_offsets`, `ple.head_vocab_sizes`)
carry 8 entries while `qwen4_init_meta` requires 16, its GQA ratio 24/2 is not
a power of two, and its GGUF is a multi-shard split (three main shards plus a
28.8 GB PLE shard) rather than the supported Qwen4 two-file pair. Llama 3.2 1B
declares `head_dim` 64 instead of 128; none of these are included in the
catalog.

Formats and tensor shapes must also be accepted by that loader. The plugin
rejects unsupported/undeclared overall quantizations and split files early
(except the Qwen4 two-file pairs above); upstream validates the full tensor
layout when loading. Architecture alone is not a promise that an arbitrary
quantized checkpoint works. The pinned model catalog includes the nine Qwen4
two-file quantizations, ten Qwen3.6-35B-A3B single-file quantizations, Qwen3
and Qwen3.5 distributions with verified Hub revisions, sizes and SHA-256
digests. It claims text inference only.

1. Use native Linux x86-64 and a supported NVIDIA Ampere/Ada GPU, with accessible
   `/dev/nvidia*` devices and an upstream-compatible NVIDIA kernel driver.
   WSL2 exposes `/dev/dxg`, which cannot satisfy the official NVRM transport.
   Windows/WSL2 GPU serving and a CPU HTTP fallback are not declared.
2. Install build tools: `git make nasm binutils python3 gawk`.
3. Install this package on the Plugins page. On Local Engines, install
   **Official llm.asm**. The package clones the official repository, verifies
   its origin and pinned revision, then runs `make -C 00-engine linux`.
4. Download a catalog GGUF or import a compatible single-file GGUF, and start it
   with llm.asm. No Prepare action or `tokenizer.json` is required.
5. Optionally set the GPU ordinal (PCI bus order) in the model's engine settings.
   The run's context maps to `--max-seq`; the backend's current limit and
   trained context bound it.
   Select FP16 or FP32 KV explicitly, or leave it empty for the upstream default.
   Tune performs real launches of both precisions and saves the winning value.

## Supported execution path

The plugin installs and serves on native Linux x86-64. Windows has no local
installation action. WSL-specific compilation and SSH deployment are not
implemented. ISO export remains a separate CLI build-and-boot workflow.
The console labels the pin as a source version and links to the full commit.

The process plan runs the official facade and resident server:

```text
llm-asm serve MODEL.gguf -- --host 127.0.0.1 --port PORT \
  --engine /.../asm-llm-gpu --template qwen3 \
  --engine-args --serve-abi --gpu 0 --max-seq CONTEXT
```

`--engine-args` is the adapter's readable form: `llm-asm-http.py` expands the
trailing values into the repeated `--engine-arg VALUE` pairs the pinned
official server CLI actually parses (its `engine_extra_args` table holds at
most 16 values). The legacy repeated form still passes through unchanged.
Model `extraArgs` from the console hold argument values only: the reserved
`--engine-arg` / `--engine-args` tokens are refused there, because the plugin
generates the wrapper form itself.

The server uses the **model path** as its advertised model ID and gives that
same path to its inference child. OCR preserves the gateway's `local/<name>`
registration and resolves the upstream ID through `resolveModelId`; it never
substitutes an alias for the file the child opens. Server/child lifetime is
owned by the existing run supervisor and upstream's child-death handling.

The official static server's documented surface is text chat/completions,
buffered and SSE, with usage/cache accounting. Its current documented limits
include 64 KiB request bodies and 2,048 generated tokens. The plugin's request
adapter explicitly defaults omitted output limits to 2,048 on both text and
tool paths; it does not inherit the native server's 64-token default. Explicit
smaller limits remain unchanged and produce a `length` finish when exhausted.
The package's default temperature is 0 (greedy decoding), on every supported
backend and on both text and tool paths. Missing/null temperature uses this
documented default; an explicitly supplied temperature is preserved. The pinned
upstream's unspecified-temperature path measured approximately 5 tok/s versus
approximately 240 tok/s at explicit zero on the validation rig. This default
policy does not claim to repair nonzero-temperature performance.
The request
guard runs on BOTH buffered and streaming paths before any upstream call.
Qwen3, Qwen3.5 dense/MoE and Qwen4 launch a package-owned Python HTTP adapter over the official raw
completion endpoint. It renders the model family's function-tool template, preserves
tool definitions and history, and converts complete calls into buffered/SSE
`tool_calls`. Token generation stays in the official SASS process. The adapter
owns that process and stops it on shutdown. Tool dialects are registered adapters
(`qwen3`, `qwen35`, `qwen4`, and `none` for tools-off): the registry keys are the
`--tool-format` CLI choices and the capability `format` reported to the gateway,
and each adapter owns only its tools preamble, history/tool-result rendering,
generation prefix and call codec while transport, request policy and streaming
stay shared. The plugin's architecture table (`ARCH_SPECS` in `index.ts`) maps
each family to its backend binary, tool dialect, chat template and context cap in
one row. Qwen3 uses JSON call blocks;
Qwen3.5 uses native `<function=...>` / `<parameter=...>` blocks and Qwen4 uses
its own XML template (reasoning-effort system lead, tight think blocks on
assistant turns, native tool-role result turns, and tool results ordered by the
preceding assistant call ids when every id resolves); the generation prefix
closes Qwen4's empty think block exactly as the template does. Parameter schemas may mix `string` with other JSON kinds (such as
`["string","null"]` or a boolean-or-string union): a decoded JSON literal must
match one of the declared kinds, otherwise the raw text is kept as the string.
Unresolved parameter types and reserved delimiters in history are refused before
generation rather than guessed. This dialect selection is independent of model
size and filename. Other architectures retain their
native text endpoint and refuse tool requests. Strict constrained tool schemas,
developer messages, reasoning replay, vision, structured output, cache
breakpoints on tools/messages/content parts and unsupported sampling controls
are refused with `400 unsupported_parameter`; they are never silently dropped.
Request-level prompt-cache routing hints (`prompt_cache_key`/`retention`, the
gateway's `cache` field) are accepted because the native server has no routing
key and caches prefixes automatically. Plain text
requests from another OCR surface can pass through canonical conversion when
every requested feature is supported.

Resource estimates use the pinned vendor planner's matching allocation layout:
`phase07-native` for Qwen3 and `phase08-padded-gguf` for Qwen3.5 dense/MoE.
The budget includes weights, KV and recurrent state at the selected context and
precision. A mismatched layout or PLE sidecar leaves the estimate unavailable;
scratch space and driver overhead remain excluded. The executable loader still
validates shapes and codecs at startup; an architecture match is not a guarantee
that every checkpoint or device fits.

## Per-model UEFI ISO export

The bare-metal route packages the engine, bootloader, firmware and model into
a bootable ISO. It is a separate build-and-boot workflow, not a model format
needed by Linux serving. The included export tool invokes upstream's
`00-engine/baremetal` builder for the Qwen3.5 GPU OS.

Build on Linux or **inside WSL2** (WSL can build the ISO; its GPU interface is
not used). Install `git make nasm binutils python3 gawk dpkg dosfstools mtools xorriso`.
The first export automatically prepares pinned NVIDIA inputs under
`<buildRoot>/iso-assets/`. It downloads the official firmware package as DATA,
verifies its digest, extracts only the required firmware and license, and
downloads four generated bindata sources plus their license at an immutable
NVIDIA commit. No driver or kernel module is installed. To prefetch separately:

```sh
python3 plugins/llm-asm-engine/bridge.py setup-iso \
  --root "$PWD/llm-asm-iso-build" \
  --revision 1e322b3a3b0780cc1bc49f193e1e9db949b05888
```

For an offline build, supply `--firmware` and `--nvidia-source` pointing to:

- R610 `610.43.02` `gsp_ga10x.bin`, whose SHA-256 must be
  `00da3fd9b41db8afd661c9dcec2a32a31d3c14b93e6d7112d4fb3f46876525ce`.
- [NVIDIA open-gpu-kernel-modules 610.43.02](https://github.com/NVIDIA/open-gpu-kernel-modules/tree/610.43.02),
  including its generated GA102/AD102 bindata files.

```sh
python3 plugins/llm-asm-engine/bridge.py iso \
  --root "$PWD/llm-asm-iso-build" \
  --revision 1e322b3a3b0780cc1bc49f193e1e9db949b05888 \
  --model /models/Qwen3.5-35B-A3B-Q4_K_M.gguf \
  --target nvidia-ga10x --out /images/llm-asm-35b.iso
```

For Ada, use `--target nvidia-ad10x`, subject to upstream's device support. A
Qwen4 ISO export takes the main shard plus its verified IQ4_NL PLE table via
`--ple`; for catalog entries from `UD-Q5_K_S` upward that table is the shared
`UD-IQ4_XS` PLE shard. Use a separate
build root from the managed serving runtime. The exporter verifies firmware,
generates the GPU loader's firmware manifest, and avoids the upstream legacy
ASML fixture dependency. Model paths are passed through safe symlink names
before entering Make recipes. Failed builds publish no final ISO, and existing
output is never overwritten. The official CLI first inspects the container to
refuse unsupported architectures and split sets. Staging uses the build disk,
not `/tmp` (which may be RAM-backed). The exporter checks disk space, ISO9660
descriptors and embedded GGUF/PLE extents before publication. Each build root
has a process lock. NASM relocation warning options are probed for compatibility
with 2.16 and newer compilers. Disk space must cover the staged ISO and final copy.

Boot the ISO on supported UEFI hardware or a VM with **GPU PCI passthrough**,
OVMF/q35 and sufficient RAM (upstream recommends at least 1.5 times total
GGUF/PLE size). The GPU OS exposes its own HTTP endpoint and boot bearer token.
Point a normal OpenAI-compatible provider at that endpoint to route requests
through OCR. The plugin does not provision passthrough, reboot the host, or
pretend an externally booted appliance is a spawned local process. ISO export
currently uses the package CLI; there is no model-page ISO button.

## Tool dialect resources (built-in and external)

Prompt templates, chat frames, call delimiters and codecs are **data**, not
Python literals: they live in `dialects/*.json`, with shared policy/template
resources in `dialects/common.json` and Jinja chat templates under
`dialects/templates/`. `llm-asm-http.py` and `qwen_xml_codec.py` contain no
model-family prompt strings or delimiter tags; they load the registry at
startup and render/decode from it.

* **Built-in**: bundled JSON dialect definitions and templates (for Qwen4 the
  official `tokenizer.chat_template` extracted from the GGUF is shipped as
  `dialects/templates/qwen4.jinja`, rendered with the vendored Jinja2 engine).
* **External dialects**: `--dialects-dir DIR` (repeatable) or
  `OCR_LLM_ASM_DIALECTS_DIR` (path-separated) overlays additional JSON files on
  the built-ins. An external file can replace a dialect or use
  `{"id":"name","extends":"qwen4", ...}` for partial overrides.
* **External templates** (highest precedence first): `--chat-template FILE`;
  tokenizer files shipped beside `--model` (`chat_template.jinja`,
  `chat_template.json`, or `chat_template` inside `tokenizer_config.json`, in
  the model directory, its parent, or a `tokenizer/` subdirectory — reported
  as `external-dir`); the model's own GGUF `tokenizer.chat_template` read via
  the pure-stdlib metadata reader (`gguf_meta.py`, reported as
  `external-gguf`); then the built-in source for dialects that opt in
  (`allowModelTemplate`, currently Qwen4). A missing, unreadable or
  syntactically invalid explicit template fails startup instead of silently
  falling back.
* No host Python packages are required: Jinja2 and MarkupSafe are vendored in
  `vendor/` (licenses alongside). A built-in template source is reported by
  `GET /ocr-llm-asm/capabilities` as `templateSource`
  (`builtin` / `external-file` / `external-gguf` / `structured`).

## Upgrade and verification

Managed official files live under `<ocrHome>/engines/llm-asm/official/`. Existing
`<ocrHome>/llm-asm/` directories migrate on engine registration through the core
storage migration, preserving old fork artifacts without using them as official
runtime readiness markers. The old fork's
runtime/venv and prepared `.asmbin` data cannot satisfy official readiness; they
are retained as operator data. Runtime removal withdraws only the official
completion marker. Old tokenizer/PTX profile fields are pruned. The catalog
fingerprint changes, so the core discards snapshots for the former fork.

```sh
bun run typecheck
bun run test llm-asm-engine
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
  -s plugins/llm-asm-engine/tests -p 'test_*.py' -v
bun run plugins:build
```

See [VALIDATION.md](VALIDATION.md) for the evidence and untested hardware paths.
