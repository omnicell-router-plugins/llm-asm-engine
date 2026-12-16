import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { EngineDef } from '../../backend/src/local/engines.js';
import type { EngineHostSdk, EngineRuntime, EngineServeInput, EngineServeVerdict, EngineAssetResult } from '../../backend/src/local/engine-runtime.js';
import { CATALOG } from './catalog.js';
import { refreshLlmAsmCatalog } from './catalog-refresh.js';
import { validateRequest } from './request.js';
import { memoryEstimator } from './estimate.js';

export const REPOSITORY = 'alesha-pro/llm.asm';
export const REVISION = '1e322b3a3b0780cc1bc49f193e1e9db949b05888';
export const ENGINE_ID = 'llm-asm';
const text = (en: string, zh: string) => ({ 'en-US': en, 'zh-CN': zh });
const bridge = fileURLToPath(new URL('./bridge.py', import.meta.url));
const pleExtractor = fileURLToPath(new URL('./ple_extract.py', import.meta.url));
const toolServer = fileURLToPath(new URL('./llm-asm-http.py', import.meta.url));
const supported = () => process.platform === 'linux' && process.arch === 'x64' && !fs.existsSync('/dev/dxg');
const BINARIES = ['llm-asm', 'asm-llm-server', 'asm-llm-gpu', 'qwen35', 'multi-arch'];
const TARGET = 'sm86-sm89';

export const FAMILY_ARCHES = ['qwen3', 'qwen35', 'qwen35moe', 'qwen4exp', 'qwen3moe', 'qwen2', 'llama'] as const;

const MODEL_TYPE_TO_ARCH: Record<string, string> = {
  qwen3: 'qwen3',
  qwen3_5: 'qwen35',
  qwen3_5_text: 'qwen35',
  qwen3_5_moe: 'qwen35moe',
  qwen3_5_moe_text: 'qwen35moe',
  qwen4: 'qwen4exp',
  qwen4_moe: 'qwen4exp',
  qwen3_moe: 'qwen3moe',
  qwen2: 'qwen2',
  llama: 'llama',
};

export function archForModelType(modelType: unknown): string | undefined {
  return typeof modelType === 'string' ? MODEL_TYPE_TO_ARCH[modelType.toLowerCase()] : undefined;
}

export function derivedPlePath(modelPath: string): string {
  return modelPath.replace(/\.gguf$/i, '-PLE.gguf');
}

/** Native ordinals use host PCI order, which differs from container CUDA ids. */
export function gpuOrdinal(explicit?: string): string {
  if (explicit) return explicit;
  const proc = '/proc/driver/nvidia/gpus';
  try {
    const cards = fs.readdirSync(proc).sort().map(pci => {
      const info = fs.readFileSync(path.join(proc, pci, 'information'), 'utf8');
      return info.match(/Device Minor:\s*(\d+)/)?.[1];
    });
    const visible = cards.findIndex(minor => {
      if (minor == null) return false;
      try { fs.accessSync(`/dev/nvidia${minor}`, fs.constants.R_OK | fs.constants.W_OK); return true; } catch { return false; }
    });
    if (visible >= 0) return String(visible);
  } catch { /* No local NVIDIA inventory; native preflight reports that axis. */ }
  return '0';
}

/** Architecture dispatch mirrors the official CLI. */
export function backendFor(arch: string | undefined): string | undefined {
  if (arch === 'qwen35' || arch === 'qwen35moe' || arch === 'qwen4exp') return 'qwen35';
  if (arch === 'qwen3') return 'asm-llm-gpu';
  if (arch === 'llama' || arch === 'qwen2' || arch === 'qwen3moe') return 'multi-arch';
  return undefined;
}

export function toolFormatFor(arch: string | undefined): string | undefined {
  return arch === 'qwen3' ? 'qwen3' : arch === 'qwen35' || arch === 'qwen35moe' ? 'qwen35' : undefined;
}

export function normalizeProfile(raw: unknown): { ok: true; profile: Record<string, string> } | { ok: false; code: string; error: string } {
  if (raw != null && (typeof raw !== 'object' || Array.isArray(raw))) return { ok: false, code: 'profile-shape', error: 'Profile must be an object' };
  const input = (raw ?? {}) as Record<string, unknown>;
  const profile: Record<string, string> = {};
  if (input.defaultTemperature != null && input.defaultTemperature !== '') {
    const value = Number(input.defaultTemperature);
    if (typeof input.defaultTemperature === 'boolean' || !Number.isFinite(value) || value < 0 || value > 2) return { ok: false, code: 'temperature-range', error: 'Default temperature must be in 0..2' };
    profile.defaultTemperature = String(value);
  }
  if (input.gpu != null && input.gpu !== '') {
    if (!/^\d{1,2}$/.test(String(input.gpu))) return { ok: false, code: 'gpu-ordinal', error: 'GPU must be a PCI-order ordinal from 0 to 99' };
    profile.gpu = String(input.gpu);
  }
  if (input.ple != null && input.ple !== '') {
    if (typeof input.ple !== 'string' || !path.isAbsolute(input.ple) || input.ple.includes('\0')) return { ok: false, code: 'ple-path', error: 'PLE GGUF must be an absolute file path' };
    profile.ple = input.ple;
  }
  if (input.kv != null && input.kv !== '') {
    if (!['fp16', 'fp32'].includes(String(input.kv))) return { ok: false, code: 'kv-precision', error: 'KV precision must be fp16 or fp32' };
    profile.kv = String(input.kv);
  }
  return { ok: true, profile };
}

export function createPlugin(host: EngineHostSdk) {
  let installing = false;
  const toolCapabilities = new Map<string, boolean>();
  // The fork's runtime marker and converted weights never satisfy this runtime.
  const root = () => path.join(host.engineInstallRoot(), ENGINE_ID, 'official');
  const binDir = () => path.join(root(), 'source', '00-engine', 'bin');
  const binary = (name: string) => path.join(binDir(), name);
  const ready = () => {
    try {
      const marker = JSON.parse(fs.readFileSync(path.join(root(), 'runtime.json'), 'utf8'));
      return marker.repository === REPOSITORY && marker.revision === REVISION
        && BINARIES.every(name => {
          fs.accessSync(binary(name), fs.constants.X_OK);
          return fs.statSync(binary(name)).isFile() && fs.statSync(binary(name)).size > 0;
        });
    } catch { return false; }
  };
  const profileOf = (raw: unknown) => {
    const result = normalizeProfile(raw);
    if (!result.ok) throw new Error(result.error);
    return result.profile;
  };
  function serves({ meta, modelPath, profile }: EngineServeInput): EngineServeVerdict {
    const backend = backendFor(meta?.arch);
    if (!meta?.ok || !backend || meta.adapter || meta.control) return { serves: false, reason: `Official llm.asm has no GPU backend for ${meta?.arch ?? 'this non-GGUF input'}` };
    if (!modelPath.toLowerCase().endsWith('.gguf')) return { serves: false, reason: 'Official GPU engines load GGUF weights directly' };
    if (Buffer.byteLength(modelPath, 'utf8') > 255) return { serves: false, reason: 'The official HTTP server limits its model ID (the GGUF path) to 255 UTF-8 bytes' };
    if (/-\d{5}-of-\d{5}\.gguf$/i.test(modelPath)) return { serves: false, reason: 'Official llm.asm requires a single-file GGUF; merge the shards first' };
    if (meta.fileType === 41 || /(?:Q1_0|Q2_0|PQ2_0)/i.test(path.basename(modelPath))) return { serves: false, reason: 'Ternary fork weights are not supported by the official SASS loaders' };
    const formats = backend === 'qwen35' ? [0, 1, 7, 14, 15, 16, 17, 18, 30, 32] : [0, 1, 7, 14, 15, 18];
    if (meta.fileType == null || !formats.includes(meta.fileType)) return { serves: false, reason: `Unsupported or undeclared GGUF quantization ${meta.fileType ?? 'unknown'} for the official ${backend} loader` };
    if (process.platform !== 'linux' || process.arch !== 'x64') {
      return { serves: false, family: true, reason: 'Official llm.asm SASS serving requires native Linux x86-64 (not supported on Windows/macOS); UEFI ISO builds can be booted separately.' };
    }
    if (!supported()) {
      return { serves: false, family: true, reason: 'WSL2 (/dev/dxg) is not supported: official llm.asm requires native Linux x86-64 with /dev/nvidia* NVRM devices. UEFI ISO builds can be booted separately.' };
    }
    let p: Record<string, string>;
    try { p = profileOf(profile); } catch (error) { return { serves: false, family: true, reason: String(error) }; }
    if (p.ple && backend !== 'qwen35') return { serves: false, family: true, reason: 'PLE GGUF is supported only by the Qwen3.5/Qwen4 backend' };
    if (p.ple && !fs.existsSync(p.ple)) return { serves: false, family: true, needsSetup: true, reason: `Missing PLE GGUF: ${p.ple}` };
    if (meta.arch === 'qwen4exp' && !p.ple && !fs.existsSync(derivedPlePath(modelPath))) {
      return { serves: false, family: true, buildable: true, reason: 'Qwen4 requires a derived PLE GGUF; click Build to extract PLE into a sidecar' };
    }
    if (!ready()) return { serves: false, family: true, code: 'runtime-required', part: { asset: 'runtime', name: 'official llm.asm SASS runtime' }, reason: 'Install the official llm.asm runtime from Local Engines' };
    return { serves: true, family: true };
  }
  const runtime: EngineRuntime = {
    estimateResources: memoryEstimator(host, () => binary('llm-asm')),
    placement: 'engine', accepts: { ngl: false, kv: false, spec: false, vision: false },
    validateRequest: async (request, context) => {
      const needsTools = Boolean(request.tools?.length || request.toolChoice || request.parallelToolCalls != null || request.input.some(item => item.type === 'tool_call' || item.type === 'tool_result'));
      const format = toolFormatFor(context?.meta?.arch);
      if (!needsTools || !format || !context) return validateRequest(request);
      let enabled = toolCapabilities.get(context.runId);
      if (enabled === undefined) {
        try {
          const response = await fetch(`${context.base.replace(/\/v1\/?$/, '')}/ocr-llm-asm/capabilities`, { signal: AbortSignal.timeout(2000) });
          const value = response.ok ? await response.json() as { functionTools?: boolean; format?: string } : null;
          enabled = value?.functionTools === true && value.format === format;
        } catch { enabled = false; }
        if (toolCapabilities.size >= 64) toolCapabilities.clear();
        // A transient readiness/network failure must not disable tools for
        // the lifetime of a recovered run. Only cache verified capabilities.
        if (enabled) toolCapabilities.set(context.runId, true);
      }
      return validateRequest(request, enabled);
    },
    tune: { candidates: () => [{ patch: { kv: 'fp16' }, label: 'FP16 KV' }, { patch: { kv: 'fp32' }, label: 'FP32 KV' }] },
    recommendLaunch: (input) => {
      const prev = (() => { try { return profileOf(input.profile); } catch { return {}; } })();
      const ctx = Math.max(128, Math.min(host.defaultCtx(), input.meta?.maxCtx || 32768, backendFor(input.meta?.arch) === 'qwen35' ? 65536 : 32768));
      // FP16 KV uses half the VRAM and half the memory bandwidth of FP32 on SASS.
      const kv = 'fp16';
      const profile: Record<string, unknown> = {
        kv,
        defaultTemperature: 0,
        ...(prev.gpu ? { gpu: prev.gpu } : {}),
        ...(prev.ple ? { ple: prev.ple } : {}),
      };
      const ctxLabel = ctx >= 1024 ? `${Math.round(ctx / 1024)}K` : String(ctx);
      return {
        options: { ctx, extraArgs: [] },
        profile,
        summary: {
          'zh-CN': `SASS 原生加速 · ${ctxLabel} 上下文 · ${kv.toUpperCase()} KV · 贪心解码`,
          'en-US': `Native SASS · ${ctxLabel} ctx · ${kv.toUpperCase()} KV · Greedy default`,
        },
      };
    },
    catalog: () => CATALOG,
    catalogRefresh: ({ signal }) => refreshLlmAsmCatalog(host, { signal }),
    familyArches: [...FAMILY_ARCHES],
    archForModelType,
    serves,
    verdictStale: ({ filePath, profile, verdict }) => {
      const current = serves({ modelPath: filePath, meta: host.readGgufMeta(filePath), profile });
      return (['serves', 'family', 'code', 'needsSetup', 'buildable', 'reason'] as const).some(key => current[key] !== verdict[key]);
    },
    pruneProfile: p => Object.keys(p).filter(key => !['gpu', 'ple', 'kv', 'defaultTemperature'].includes(key)),
    resolveCtx: ({ requested, meta }) => Math.max(128, Math.min(requested || host.defaultCtx(), meta?.maxCtx || 32768, backendFor(meta?.arch) === 'qwen35' ? 65536 : 32768)),
    // --model is BOTH the child's file path and the server's advertised ID.
    // An alias here would make the child open a nonexistent weights file.
    resolveModelId: async ({ modelPath }) => modelPath,
    profile: {
      intro: text('Default temperature is 0 (greedy); explicit request temperatures are preserved. GGUF includes the tokenizer. GPU ordinals follow PCI bus order. Qwen4 can require a separate PLE GGUF.', '默认温度为 0（贪心生成），请求显式设置的温度保持不变。GGUF 自带分词器。GPU 编号按 PCI 总线顺序排列。Qwen4 可能需要单独的 PLE GGUF。'),
      groups: [{ id: 'gpu', label: text('Official SASS runtime', '官方 SASS 运行时'), fields: [
        { key: 'defaultTemperature', kind: 'number', defaultValue: 0, min: 0, max: 2, step: 0.1, label: text('Default temperature', '默认温度'), hint: text('Used when the request omits temperature; explicit values win. Restart to apply. Zero is greedy; nonzero sampling is slower in this runtime.', '请求未传温度时使用，显式请求值优先。重启模型后生效。0 为贪心生成；当前运行时非零温度较慢。') },
        { key: 'gpu', kind: 'text', label: text('GPU ordinal', 'GPU 编号'), placeholder: 'auto', hint: text('Empty selects the first accessible GPU in host PCI order, including cloud containers.', '留空按宿主机 PCI 顺序自动选择可访问的显卡，适用于云容器。') },
        { key: 'ple', kind: 'text', label: text('PLE GGUF (optional)', 'PLE GGUF（可选）'), picker: 'file', mono: true },
        { key: 'kv', kind: 'select', label: text('KV cache precision', 'KV 缓存精度'), hint: text('Empty keeps the upstream default; FP16 uses less VRAM. Tune measures both precisions on this model.', '留空使用上游默认值；FP16 节省显存。调优会在此模型上实测两种精度。'), options: [
          { value: 'fp16', label: 'FP16' }, { value: 'fp32', label: 'FP32' },
        ] },
      ] }],
      normalize: normalizeProfile,
      paths: p => { const ple = profileOf(p).ple; return ple ? [ple] : []; },
      describe: (p, ctx) => { const profile = profileOf(p); return { argv: ['--gpu', profile.gpu || '0', '--max-seq', String(ctx), ...(profile.kv ? [`--kv-${profile.kv}`] : [])], features: [] }; },
    },
    launchTargets: () => ready() && supported() ? [{ target: TARGET, version: REVISION, installDir: root(), binaries: [binary('llm-asm')], installedAt: fs.statSync(path.join(root(), 'runtime.json')).mtimeMs }] : [],
    assets: () => [{ id: 'runtime', kind: 'front-end', label: text('Official llm.asm (static Linux SASS engines)', '官方 llm.asm（Linux 静态 SASS 引擎）'), name: root(),
      description: text('Build pinned official binaries on native Linux x86-64. UEFI ISO export is a separate build-and-boot workflow.', '在原生 Linux x86-64 上从固定版本的官方源码编译运行时。UEFI ISO 导出使用单独的构建和引导流程。'),
      ...(supported() ? { offered: { version: REVISION } } : {}),
      ...(ready() ? { installed: { version: REVISION, installDir: root(), managed: true } } : {}),
    }],
    installAsset: async (asset, opts): Promise<EngineAssetResult> => {
      if (asset !== 'runtime' || !supported()) return { ok: false, code: 'unsupported', error: 'Install requires native Linux x86-64; build UEFI media separately using the package CLI' };
      if (installing) return { ok: false, code: 'install-busy', error: 'Runtime installation already running' };
      if (opts.signal?.aborted) return { ok: false, code: 'cancelled', error: 'Installation cancelled' };
      installing = true;
      try {
        return await new Promise<EngineAssetResult>(resolve => {
          const child = host.spawnChild('python3', ['-B', bridge, 'install', '--root', root(), '--revision', REVISION], { cwd: host.ocrHome(), env: { ...process.env, ...host.proxyEnv() }, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
          const lines: string[] = [];
          opts.onEvent?.({ type: 'stage', stage: 'resolve' });
          const line = (value: string) => { lines.push(value); if (lines.length > 30) lines.shift(); };
          host.pipeChildLines(child.stdout, line); host.pipeChildLines(child.stderr, line);
          const abort = () => host.killChild(child);
          const finish = (result: EngineAssetResult) => { opts.signal?.removeEventListener('abort', abort); resolve(result); };
          opts.signal?.addEventListener('abort', abort, { once: true });
          child.on?.('error', (error: Error) => finish({ ok: false, code: 'install-failed', error: error.message }));
          child.on?.('exit', (code: number | null) => finish(opts.signal?.aborted ? { ok: false, code: 'cancelled', error: 'Installation cancelled' } : code === 0 && ready() ? { ok: true, fetched: true } : { ok: false, code: 'install-failed', error: lines.join('\n') || 'Official source build failed' }));
          if (opts.signal?.aborted) abort();
        });
      } finally { installing = false; }
    },
    removeAsset: async asset => {
      if (asset !== 'runtime') return { ok: false, code: 'unknown-asset', error: 'Unknown asset' };
      fs.rmSync(path.join(root(), 'runtime.json'), { force: true });
      return { ok: true, fetched: false };
    },
    build: async ({ modelPath, meta, profile }) => {
      if (!meta?.ok || meta.arch !== 'qwen4exp') {
        return { code: 'nothing-to-do', error: 'Only Qwen4 models require PLE sidecar extraction' };
      }
      let p: Record<string, string>;
      try { p = profileOf(profile); } catch (error) { return { code: 'build-refused', error: String(error) }; }
      const pleOut = derivedPlePath(modelPath);
      if ((p.ple && fs.existsSync(p.ple)) || fs.existsSync(pleOut)) {
        return { code: 'nothing-to-do', error: 'PLE sidecar GGUF is already present' };
      }
      return [{
        key: 'ple-extract',
        name: 'Extract Qwen4 PLE GGUF',
        cmd: 'python3',
        args: ['-B', pleExtractor, '--model', modelPath, '--out', pleOut],
        cwd: path.dirname(modelPath),
        port: 0,
        aux: false,
        skipIf: () => fs.existsSync(pleOut),
      }];
    },
    spawnPlan: async (facts, services) => {
      const verdict = serves({ modelPath: facts.modelPath, profile: facts.profile, meta: host.readGgufMeta(facts.modelPath) });
      if (!verdict.serves) return { error: verdict.reason || 'Model cannot run' };
      const p = profileOf(facts.profile);
      const arch = host.readGgufMeta(facts.modelPath)?.arch;
      const tools = toolFormatFor(arch);
      const upstreamPort = await services.allocatePort();
      const args = ['serve', facts.modelPath, '--', '--host', facts.host, '--port', String(upstreamPort),
        '--engine', binary(backendFor(arch)!), '--template', arch === 'llama' ? 'llama3' : arch === 'qwen3' || arch === 'qwen3moe' ? 'qwen3' : 'chatml'];
      const engineArgs = ['--serve-abi', '--gpu', gpuOrdinal(p.gpu), '--max-seq', String(facts.ctx)];
      if (p.kv) engineArgs.push(`--kv-${p.kv}`);
      const plePath = p.ple || (arch === 'qwen4exp' && fs.existsSync(derivedPlePath(facts.modelPath)) ? derivedPlePath(facts.modelPath) : undefined);
      if (plePath) engineArgs.push('--ple-gguf', plePath);
      if (facts.options?.extraArgs?.length) engineArgs.push(...facts.options.extraArgs);
      if (engineArgs.length > 16) return { error: 'Official HTTP server accepts at most 16 engine argument values' };
      for (const arg of engineArgs) args.push('--engine-arg', arg);
      const defaultTemperature = Number(p.defaultTemperature ?? 0);
      return [{ key: facts.runId, requestDefaults: { temperature: defaultTemperature }, cmd: 'python3', args: ['-B', toolServer, '--host', facts.host, '--port', String(facts.port), '--upstream-port', String(upstreamPort), '--tool-format', tools ?? 'none', '--default-temperature', String(defaultTemperature), '--', binary('llm-asm'), ...args], cwd: binDir(), aux: false, port: facts.port }];
    },
  };
  const engine: EngineDef = {
    id: ENGINE_ID, name: 'llm.asm', repo: REPOSITORY,
    legacyHomeDirectory: ENGINE_ID,
    description: 'Official alesha-pro/llm.asm: static Linux SASS inference, direct GGUF loading; UEFI ISO builder included',
    binaryNames: ['llm-asm', 'llm-asm-http.py', 'asm-llm-gpu', 'asm-llm-server', 'qwen35', 'multi-arch'],
    targets: (platform, arch) => platform === 'linux' && arch === 'x64' ? [{ id: TARGET, backend: 'sass', label: 'Linux SASS (Ampere / Ada)', requires: ['nvidia-driver'], approxBytes: 0 }] : [],
    matchAssets: () => null,
    resolveRelease: async () => ({ kind: 'source', tag: REVISION, assets: [] }),
    recommendTarget: d => d.arch === 'x64' && d.nvidia && supported() ? TARGET : null,
    runtime,
  };
  return { engine, environment: async () => [
    { code: 'platform', status: supported() ? 'present' as const : 'unsupported' as const },
    { code: 'runtime', status: ready() ? 'present' as const : 'missing' as const },
    { code: 'nvrm', status: supported() ? fs.existsSync('/dev/nvidiactl') ? 'present' as const : 'missing' as const : 'unknown' as const },
  ] };
}
