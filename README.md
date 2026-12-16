# Official llm.asm engine for OmniCellRouter

This optional API 3 `local-engine` package integrates
[alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm), pinned to
`1e322b3a3b0780cc1bc49f193e1e9db949b05888`. Version 0.2 replaces the
previous PTX fork integration completely.

## Native Linux serving

The official `00-engine` GPU engines load a **single GGUF directly**, including
its tokenizer. The source build produces static NASM/SASS executables, without
libc, libcuda, a CUDA toolkit, a Python inference server or a conversion venv.
Supported dispatch follows the upstream backend families:

| GGUF architecture | Executable |
| --- | --- |
| `qwen3` | `asm-llm-gpu` |
| `qwen35`, `qwen35moe`, `qwen4exp` | `qwen35` |
| `qwen2`, `llama`, `qwen3moe` | `multi-arch` |

Formats and tensor shapes must also be accepted by that loader. The plugin
rejects unsupported/undeclared overall quantizations and split files early;
upstream validates the full tensor layout when loading. Architecture alone is
not a promise that an arbitrary quantized checkpoint works. The pinned model
catalog includes Qwen3 Q8_0 and Qwen3.5 Q8_0/Q4_K_M distributions with verified
Hub revisions, sizes and SHA-256 digests. It claims text inference only.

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
   For Qwen4, select its matching PLE GGUF. The run's context maps to
   `--max-seq`; the backend's current limit and trained context bound it.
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
  --engine-arg --serve-abi --engine-arg --gpu --engine-arg 0 \
  --engine-arg --max-seq --engine-arg CONTEXT
```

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
Qwen3 and Qwen3.5 dense/MoE launch a package-owned Python HTTP adapter over the official raw
completion endpoint. It renders the model family's function-tool template, preserves
tool definitions and history, and converts complete calls into buffered/SSE
`tool_calls`. Token generation stays in the official SASS process. The adapter
owns that process and stops it on shutdown. Qwen3 uses JSON call blocks;
Qwen3.5 uses native `<function=...>` / `<parameter=...>` blocks and decodes
parameter types from the supplied schema. Ambiguous top-level string unions,
unresolved parameter types and reserved delimiters in history are refused before
generation rather than guessed. This dialect selection is independent of model
size and filename. Other architectures retain their
native text endpoint and refuse tool requests. Strict constrained tool schemas,
developer messages, reasoning replay, vision, structured output,
cache directives and unsupported sampling controls are refused with
`400 unsupported_parameter`; they are never silently dropped. Plain text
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
`00-engine/baremetal` builder for the Qwen3.5/Qwen4 GPU OS.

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

For Qwen4, add `--ple /models/Qwen4-35B-A3B-PLE.gguf`. For Ada, use
`--target nvidia-ad10x`, subject to upstream's device support. Use a separate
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
