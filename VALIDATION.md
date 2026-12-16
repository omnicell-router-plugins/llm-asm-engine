# Official upstream validation — 2026-12-14

Source: `alesha-pro/llm.asm`, commit
`1e322b3a3b0780cc1bc49f193e1e9db949b05888`.

The former fork's 2026-12-13 generation/cache smoke tests do not validate this
implementation and are not carried forward as evidence.

Verified in this checkout:

- `bun run typecheck`: backend, frontend and all 13 dev-tree plugins clean.
- Plugin TypeScript tests: 19 tests, no failures. Covers official source,
  backend dispatch, incompatible host/format gates, fork-runtime isolation,
  direct GGUF paths, PLE/KV/context propagation, served-ID resolution, catalog
  pins and rejection of unsupported prompt/parameter semantics.
- Python builder/assets tests: 10 tests, no failures. Covers wrong origin/revision,
  build failure marker withdrawal, ISO target/GGUF/PLE mapping, path quoting,
  failed-build publication and firmware mismatch refusal. ISO unit tests use
  build fixtures; actual media builds are recorded separately below.
- Core local-provider and tune tests cover rejection on both transports before
  any HTTP call, execution of declared candidates and saving the winning KV
  patch. Other engines retain the default candidate grid.
- Relevant TypeScript regression run: 110 passed across the plugin, local
  provider, runner, engine registry and tune suites.
- Actual official `make -C 00-engine linux` completed under Ubuntu 24.04 WSL2.
  Produced `llm-asm`, `asm-llm-server`, `asm-llm-gpu`, `qwen35`, `multi-arch`
  and the upstream legacy `asm-llm-gpu-os` executable. This tests compilation;
  it does not establish GPU compatibility with WSL2.
- Official upstream HTTP server, CLI and scheduler CPU regression suites passed,
  including buffered/SSE mock and external-adapter transport tests, CLI dispatch
  and scheduler cache/rollback tests. All five managed binaries were checked
  with `readelf`: no dynamic interpreter, non-executable GNU stack.
- Catalog file sizes, SHA-256 LFS digests and immutable repository revisions
  read from the Hub API for the four GGUF rows on 2026-12-14.
- Fresh source installation through the actual package helper: official Git
  fetch, Linux build and runtime.json publication, without pre-seeded source.
- NVIDIA firmware package and generated GA102/AD102 sources verified against
  pinned SHA-256 digests. No driver was installed.
- Actual Ampere AND Ada EFI/ISO builds completed using the pinned firmware and
  a synthetic, valid GGUF container (NOT inference weights). Both images were
  109,117,440 bytes. `xorriso -report_el_torito plain` reported UEFI boot entries;
  ISO9660/superblock/model-extent checks passed. This exercised the NASM 2.16
  warning-option compatibility path.

Local evidence: `tmp/llm-asm-official-validation.log` and
`tmp/validate-official-llm-asm.py`, `tmp/llm-asm-official-install.log`,
`tmp/llm-asm-official-iso-validation.log` and `tmp/validate-official-iso.py`.

Native GPU validation was subsequently completed on the operator-provided
Ubuntu 22.04.5 SSH host on 2026-12-15: RTX 4090 (24564 MiB), driver 610.57.04,
Qwen3-0.6B Q8_0 at context 2048 with FP16 KV. The official source was fetched
and built on that host; the 639446688-byte model matched its catalog SHA-256.
Buffered and SSE requests through OCR generated `OK.`, both reported two
completion tokens, and the repeated stream reported 20 cached prompt tokens.
A multi-turn arithmetic request returned 50; unsupported tools were refused
with 400 `unsupported_parameter`. nvidia-smi attributed 880 MiB to the actual
`asm-llm-gpu` process. These are smoke checks, not throughput benchmarks.

Two integration findings were resolved: GGUF file_type metadata appeared after
chat_template (fixed in core with the fileType read option and scan version 21),
and the cloud container's visible GPU 0 was physical PCI ordinal 3 (saved as
gpu=3 in the engine profile; no device permissions or driver changes).

Long-context stability, token parity against a reference model, hybrid/MoE GPU
execution and physical/VFIO UEFI boot remain unverified. Local test evidence
is under `tmp/ocr-remote-validation/` (smoke.json, stream.txt, multi-turn.json).

Version 0.2.2 removes the Windows/WSL build entry and distribution setting.
Native Linux source installation and the UEFI ISO CLI remain. The earlier
WSL compilation evidence above is build verification only; it does not claim
GPU inference support. SSH deployment is deferred and has no implementation.

## Qwen3 tool validation — 2026-12-15

Plugin 0.3.0 adds a package-owned Qwen3 function-tool adapter over official raw
completions; SASS still generates every token. On the deployed RTX 4090 the
standard OCR endpoint returned add_numbers(a=17,b=25), consumed the result 42,
and emitted structured SSE tool-call deltas, tool_calls finish reason and usage.
Evidence: /root/ocr-validation/tool-smoke.json. Strict constrained decoding and
tool support for other architectures remain unsupported. Local validation:
31 TypeScript tests, 15 Python tests, full typecheck.

## 0.3.2 resource and reliability checks — 2026-12-15

The deployed plan endpoint and frontend now expose the pinned vendor CLI's
weight+KV budget, not a generic engine formula. Verified FP32 KV results for
Qwen3-0.6B: 2K=1103257600, 4K=1573019648, 8K=2512543744 bytes. Scratch/driver
allocations are explicitly excluded. The page uses the stored measured speed;
three warm samples were 822.8, 866.7, 855.3 tok/s (65-token short tests).
The initial cold reading was 28.5 tok/s and is not a steady-state estimate.
16 actual GPU requests at concurrency 8 passed; after three stream cancellations,
a subsequent request still generated successfully. 52 TypeScript and 18 Python
tests passed; full typecheck and frontend production build passed. New tests
reject a truncated upstream stream instead of synthesizing a successful finish.
Cloud reassignment changed the visible GPU from PCI ordinal 3 to 1: leaving the
GPU field empty now selects accessible device nodes automatically. No driver or
device permission modifications were made. This is bounded deployment evidence,
not certification for arbitrary models, long contexts or sustained load.

## Shared host resource display — 2026-12-15

The rebuilt gateway and frontend were deployed to the same temporary Linux host.
The launcher's main bars now use host scope for all registered engines:
baseline plus model budget before launch, measured occupancy while active.
Model attribution is collapsed detail, with combined RSS labelled explicitly.
Eight frontend tests cover projection, no double-counting, unknown/stale samples,
attribution and color boundaries; five machine sampler tests pass. Full core and
13-plugin typecheck, eight-locale validation and frontend production build pass.

Remote host-resource-smoke.json verified live host RAM/VRAM, MemAvailable-based
RAM accounting and the deployed frontend asset. A separate live-resource-smoke
verified root/child attribution (605077504 bytes combined RSS and 656408576 bytes
GPU at that sample). These are independent observations, not fixed model budgets.
No GPU driver changes or engine-specific monitoring branches were required.

## 0.3.3 multi-family adaptation and Qwen3.5-35B — 2026-12-15

The pinned Unsloth Qwen3.5-35B-A3B Q4_K_M file (22016023168 bytes,
SHA-256 3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375)
was downloaded, verified and imported on the RTX 4090 host. It runs under the
official qwen35 SASS backend at context 4096, default FP16 KV. The native planner
returned phase08-padded-gguf and a 22154783232-byte weight/KV/recurrent budget.
Measured whole-card VRAM was 23879221248 of 25757220864 bytes, including runtime
allocations excluded from that budget; attributed GPU usage was 23869784064 bytes.

Buffered Chinese replies generated 341 and 1092 tokens with natural stop, without
output truncation. A streamed reply delivered 1092 text deltas, first text at
38.7 ms and final text at 4.639 s. These outputs include model reasoning text.
The gateway benchmark persisted 192 tokens in 765 ms (251 tok/s), a short sample,
not a sustained-load claim. Native XML function calls returned arguments 17/25,
the client tool-result round trip returned 42, and SSE calls passed with arguments
aggregated across frames. Qwen3-0.6B's JSON buffered/SSE tools also passed again.

The package dispatches dialects by architecture, not parameter count or filename.
23 TypeScript and 22 Python tests pass, including cross-family context limits,
XML fragmentation/typed values/history, invalid/ambiguous schemas, and transient
capability recovery. Full core/frontend/13-plugin typecheck and package build pass.
Unlisted architectures, strict constrained decoding, PLE residency estimates and
ambiguous top-level XML string unions remain explicitly unsupported or unknown.
This does not certify every model size, quantization, device or long context.

## 0.3.4 SSE transport latency — 2026-12-15

A Playground tool-enabled request recorded 273 output tokens over 56494 ms
(4.83 tok/s), while the same 32K run's short plain benchmark remained fast.
The Python tool adapter used HTTP/1.1 token-sized writes without TCP_NODELAY;
Nagle/delayed ACK imposed approximately 200 ms per emitted chunk. Handler now
sets disable_nagle_algorithm=True, verified on an actual accepted socket in a
regression test. The 32K launch options were preserved during deployment.

After deployment, a tool-enabled 192-token gateway stream completed in 829 ms;
the gateway's decode window was 764 ms (251.3 tok/s). A plain stream completed
in 842 ms, decode window 738 ms. The first cold buffered request after restart
took 4.44 seconds; warm results must not be represented as cold-start latency.
23 Python and 23 TypeScript package tests pass. Evidence: speed-compare.json on
the validation host. No usage counts or timing values were rewritten to inflate
the display.

Correction after real Playground validation: TCP_NODELAY alone did NOT repair
the browser result. The above fast comparison used explicit temperature zero,
whereas Playground omitted temperature. A captured, otherwise identical request
limited to 64 output tokens measured 13029 ms decode with temperature omitted
(4.91 tok/s), versus 264 ms with temperature=0 (242.4 tok/s). Removing tools
while still omitting temperature measured 12971 ms (4.93 tok/s). Temperature
selection, not tool presence or page rendering, is the isolated cause of this
speed difference; the internal nonzero/default-temperature mechanism still needs
inspection. Do not claim the general Playground slowdown was fixed by 0.3.4.

## 0.3.5 explicit package defaults — 2026-12-15

The package now defaults absent/null temperature to zero on every backend through
the HTTP adapter. Explicit client values remain unchanged. This is a documented
greedy-decoding default policy, not a fix for nonzero-temperature performance.
Benchmark notes in all eight console locales state temperature zero.

Real browser test at /admin/playground, using the unmodified page request with
three default tools and NO temperature field: 475 output tokens, 2127 ms total,
displayed 231 tok/s (request req_1ff6ea35a82521232c24c909). The same prompt previously
displayed 4.8 tok/s. The user's 32K launch options were preserved during deployment.
After restart a 64-token omitted-temperature request measured a 259 ms decode
window; its 3802 ms cold TTFT remains separate and is not hidden by the rate.
25 Python and 23 TypeScript tests pass, including HTTP-level text/tool forwarding
of the default zero and explicit 0.7. Core/frontend/13-plugin typecheck, locale
validation, package build and frontend production build pass.

## 0.3.6 configurable model defaults and live display — 2026-12-15

The run page exposes defaultTemperature as a per-model engine profile number
(0..2, initial value zero). Spawn argv passes it to the HTTP adapter; primary
spawn metadata snapshots the same value on LocalRun.requestDefaults. The console
reads that live snapshot rather than the latest edited profile. Explicit request
temperature still wins and is never injected by Playground.

Real browser checks saved 0.4 through the run page, reloaded and read back 0.4,
then verified Playground still displayed the running process's zero until
restart. The saved setting was restored to zero. A real Playground request with
three default tools and no temperature generated 475 tokens in 2125 ms and showed
233 tok/s (req_b7b325d16a7d78ad5d8b4147). The 32K run remains ready.
69 TypeScript tests (including supervisor snapshot persistence and package
profile/argv checks) and 25 Python tests pass. Full typecheck, eight-locale
validation, backend compile, frontend and plugin production builds pass.
