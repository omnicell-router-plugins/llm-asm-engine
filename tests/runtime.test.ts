import { afterAll, describe, expect, test } from 'bun:test';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { ARCH_SPECS, archForModelType, archSpec, backendFor, BUILD_TOOLS, createPlugin, ctxCapFor, detectBuildDistro, FAMILY_ARCHES, installBuildToolsHint, missingBuildTools, normalizeProfile, officialGeometryVerdict, parseOsRelease, qwen4PlePath, REPOSITORY, REVISION, toolFormatFor, verifyPleGguf } from '../index.js';
import type { EngineHostSdk, EngineRunFacts } from '../../../backend/src/local/engine-runtime.js';

const home = fs.mkdtempSync(path.join(os.tmpdir(), 'ocr-official-asm-'));
const originalPlatform = process.platform;
const root = path.join(home, 'engines', 'llm-asm', 'official');
const model = path.join(home, "model 'quoted'.gguf");
fs.writeFileSync(model, 'fixture');
let meta = { ok: true, arch: 'qwen3', fileType: 7, maxCtx: 131072 };
const host = { ocrHome: () => home, engineInstallRoot: () => path.join(home, 'engines'), defaultCtx: () => 8192, readGgufMeta: () => meta } as unknown as EngineHostSdk;
const { engine, environment } = createPlugin(host);
const runtime = engine.runtime!;
const input = () => ({ modelPath: model, meta, profile: {} });
const facts = () => ({ runId: 'review', modelPath: model, profile: {}, servedName: 'alias', port: 18934, host: '127.0.0.1', ctx: 16384, preview: true, options: { extraArgs: [] } }) as unknown as EngineRunFacts;
afterAll(() => {
  Object.defineProperty(process, 'platform', { value: originalPlatform });
  fs.rmSync(home, { recursive: true, force: true });
});

describe('official llm.asm package', () => {
  test('declares no release targets; runtime is installed through its source asset only', async () => {
    expect(engine.repo).toBe('alesha-pro/llm.asm');
    // A source-built engine publishes no release archive: an empty target list
    // keeps the console's release installer disabled instead of offering a
    // download that can only fail with `asset-missing`.
    expect(engine.targets('linux', 'x64')).toEqual([]);
    expect(engine.targets('win32', 'x64')).toEqual([]);
    expect(engine.targets('darwin', 'arm64')).toEqual([]);
    await environment();
    expect(fs.existsSync(root)).toBe(false);
    expect(runtime.build).toBeUndefined();
  });
  test('toolchain preflight reports missing build tools with an install command', () => {
    const bin = fs.mkdtempSync(path.join(os.tmpdir(), 'ocr-toolchain-'));
    try {
      for (const tool of ['git', 'make', 'ld', 'python3', 'awk']) fs.writeFileSync(path.join(bin, tool), '');
      expect(missingBuildTools(bin)).toEqual(['nasm']);
      const ubuntu = detectBuildDistro({ osRelease: 'ID=ubuntu\nID_LIKE=debian\n', hasBinary: () => false });
      expect(installBuildToolsHint(['git', 'nasm'], ubuntu)).toBe('apt-get install -y git nasm');
      expect(installBuildToolsHint(['awk', 'ld'], ubuntu)).toBe('apt-get install -y gawk binutils');
      expect(missingBuildTools('')).toEqual([...BUILD_TOOLS]);
    } finally { fs.rmSync(bin, { recursive: true, force: true }); }
  });
  test('toolchain guidance follows the host distro package manager', () => {
    const distro = (osRelease: string, binaries: string[] = []) =>
      detectBuildDistro({ osRelease, hasBinary: (name) => binaries.includes(name) });
    expect(parseOsRelease('ID="rocky"\nID_LIKE="rhel centos fedora"\nNAME="Rocky Linux"')).toEqual({ ID: 'rocky', ID_LIKE: 'rhel centos fedora', NAME: 'Rocky Linux' });
    // Ubuntu / Debian use apt-get.
    expect(installBuildToolsHint(['git', 'nasm'], distro('ID=debian\n'))).toBe('apt-get install -y git nasm');
    // CentOS 7 has no dnf: yum is the correct command.
    expect(installBuildToolsHint(['git', 'nasm', 'awk'], distro('ID="centos"\nID_LIKE="rhel fedora"\nVERSION_ID="7"\n'))).toBe('yum install -y git nasm gawk');
    // CentOS Stream / Rocky / Fedora / RHEL 8+ ship dnf.
    expect(installBuildToolsHint(['git', 'nasm'], distro('ID="centos"\nID_LIKE="rhel fedora"\nVERSION_ID="9"\n', ['dnf']))).toBe('dnf install -y git nasm');
    expect(installBuildToolsHint(['git', 'ld'], distro('ID=rocky\nID_LIKE="rhel centos fedora"\n', ['dnf', 'yum']))).toBe('dnf install -y git binutils');
    expect(installBuildToolsHint(['git'], distro('ID=fedora\n', ['dnf']))).toBe('dnf install -y git');
    // Arch package name for python3 is `python`.
    expect(installBuildToolsHint(['git', 'python3'], distro('ID=arch\n'))).toBe('pacman -S --noconfirm git python');
    expect(installBuildToolsHint(['git', 'nasm'], distro('ID=alpine\n'))).toBe('apk add --no-cache git nasm');
    expect(installBuildToolsHint(['git', 'nasm'], distro('ID="opensuse-leap"\nID_LIKE="suse opensuse"\n'))).toBe('zypper install -y git nasm');
    // Missing /etc/os-release falls back to whichever package manager is on PATH.
    expect(detectBuildDistro({ osRelease: '', hasBinary: (name) => name === 'apt-get' })).toEqual({ manager: 'apt', id: '' });
    expect(detectBuildDistro({ osRelease: '', hasBinary: (name) => name === 'dnf' }).manager).toBe('dnf');
    // Unknown distro with no recognizable package manager keeps the package list.
    expect(installBuildToolsHint(['git', 'nasm'], detectBuildDistro({ osRelease: '', hasBinary: () => false }))).toBe('install these packages with your system package manager: git nasm');
  });
  test('dispatch covers official dense, hybrid, classic MoE and Qwen4 backends', () => {
    expect(['qwen3', 'qwen35', 'qwen35moe', 'qwen4exp', 'qwen2', 'llama', 'qwen3moe'].map(backendFor)).toEqual(['asm-llm-gpu', 'qwen35', 'qwen35', 'qwen35', 'multi-arch', 'multi-arch', 'multi-arch']);
    expect(['qwen3', 'qwen35', 'qwen35moe', 'qwen4exp', 'qwen2', 'llama', 'qwen3moe'].map(toolFormatFor)).toEqual(['qwen3', 'qwen35', 'qwen35', 'qwen4', undefined, undefined, undefined]);
    expect(backendFor('lfm3')).toBeUndefined();
  });
  test('arch table is the single exhaustive source for dispatch and launch traits', () => {
    expect(Object.keys(ARCH_SPECS)).toEqual([...FAMILY_ARCHES]);
    for (const arch of FAMILY_ARCHES) {
      const spec = archSpec(arch)!;
      expect(spec.backend).toBe(backendFor(arch));
      expect(spec.toolFormat).toBe(toolFormatFor(arch));
      expect(ctxCapFor(arch)).toBe(spec.ctxCap);
    }
    expect(ARCH_SPECS.llama.template).toBe('llama3');
    expect(ARCH_SPECS.qwen3.template).toBe('qwen3');
    expect(ARCH_SPECS.qwen3moe.template).toBe('qwen3');
    expect(ARCH_SPECS.qwen2.template).toBe('chatml');
    expect(ARCH_SPECS.qwen35moe.template).toBe('chatml');
    expect(ARCH_SPECS.qwen4exp).toMatchObject({ backend: 'qwen35', toolFormat: 'qwen4', template: 'chatml', ctxCap: 65536, ple: true, direct: true });
    // Prototype keys are not architectures.
    for (const key of ['constructor', 'toString', '__proto__', 'hasOwnProperty']) {
      expect(archSpec(key)).toBeUndefined();
      expect(backendFor(key)).toBeUndefined();
      expect(toolFormatFor(key)).toBeUndefined();
      expect(ctxCapFor(key)).toBe(32768);
      expect(archForModelType(key)).toBeUndefined();
    }
  });
  test('old runtime and fork model formats never enable official launches', () => {
    fs.mkdirSync(path.dirname(root), { recursive: true });
    fs.writeFileSync(path.join(path.dirname(root), 'runtime.json'), JSON.stringify({ revision: REVISION }));
    expect(runtime.launchTargets!()).toEqual([]);
    expect(runtime.serves({ ...input(), meta: { ...meta, fileType: 41 } }).serves).toBe(false);
    expect(runtime.serves({ ...input(), meta: { ...meta, arch: 'lfm3' } }).serves).toBe(false);
    expect(runtime.serves({ ...input(), modelPath: path.join(home, 'weights-00001-of-00002.gguf') }).serves).toBe(false);
    expect(runtime.serves({ ...input(), meta: { ...meta, fileType: 2 } }).serves).toBe(false);
  });
  test('Windows does not advertise WSL CUDA compatibility and separates OS vs WSL2 refusals', () => {
    Object.defineProperty(process, 'platform', { value: 'win32' });
    expect(runtime.serves(input()).reason).toContain('Windows/macOS');
    expect(runtime.serves(input()).reason).not.toContain('WSL2 (/dev/dxg)');
    expect(runtime.assets!()[0].offered).toBeUndefined();
    expect(runtime.setup).toBeUndefined();
    expect(runtime.launchTargets!()).toEqual([]);
    Object.defineProperty(process, 'platform', { value: 'linux' });
  });
  test('source version identity is preserved separately from release labels', async () => {
    expect(await engine.resolveRelease(fetch)).toEqual({ kind: 'source', tag: REVISION, assets: [] });
  });
  test('tool dialect probes recover after a transient failure and reject a mismatched dialect', async () => {
    const originalFetch = globalThis.fetch;
    let probes = 0;
    const request = { model: 'local/test', stream: false, input: [], tools: [{ type: 'function' as const, function: { name: 'f', parameters: { type: 'object' } } }] };
    const context = { ...input(), meta: { ...meta, arch: 'qwen35moe' }, base: 'http://127.0.0.1:1234/v1', runId: 'probe-recovery' };
    try {
      globalThis.fetch = (async () => { probes++; if (probes === 1) throw new Error('temporary connection failure'); return new Response(JSON.stringify({ functionTools: true, format: probes === 2 ? 'qwen3' : 'qwen35' })); }) as typeof fetch;
      expect(await runtime.validateRequest!(request, context)).not.toBeNull();
      expect(await runtime.validateRequest!(request, context)).not.toBeNull();
      expect(await runtime.validateRequest!(request, context)).toBeNull();
      expect(await runtime.validateRequest!(request, context)).toBeNull();
      expect(probes).toBe(3);
    } finally { globalThis.fetch = originalFetch; }
  });
  test('Qwen4 requests with tools require the qwen4 adapter dialect', async () => {
    const originalFetch = globalThis.fetch;
    let format = 'qwen4';
    const request = { model: 'local/qwen4', stream: false, input: [], tools: [{ type: 'function' as const, function: { name: 'f', parameters: { type: 'object' } } }] };
    const context = { ...input(), meta: { ...meta, arch: 'qwen4exp' }, base: 'http://127.0.0.1:1234/v1', runId: 'qwen4-dialect' };
    try {
      globalThis.fetch = (async () => new Response(JSON.stringify({ functionTools: format !== 'none', format }))) as typeof fetch;
      expect(await runtime.validateRequest!(request, context)).toBeNull();
      // A stale run launched with --tool-format none is refused, not allowed.
      const stale = { ...context, runId: 'qwen4-stale' };
      format = 'none';
      expect(await runtime.validateRequest!(request, stale)).not.toBeNull();
    } finally { globalThis.fetch = originalFetch; }
  });
  test('missing official build is actionable and obsolete profile knobs are pruned', () => {
    expect(runtime.serves(input()).part?.asset).toBe('runtime');
    expect(runtime.verdictStale!({ filePath: model, profile: {}, verdict: { serves: true }, meta })).toBe(true);
    expect(normalizeProfile({ tokenizer: '/old/tokenizer.json', threads: 32 })).toEqual({ ok: true, profile: {} });
    expect(normalizeProfile({ gpu: '-1' }).ok).toBe(false);
    expect(normalizeProfile({ ple: '/old/PLE.gguf' })).toEqual({ ok: true, profile: { ple: '/old/PLE.gguf' } });
    expect(normalizeProfile({ ple: 'relative.gguf' }).ok).toBe(false);
    expect(normalizeProfile({ kv: 'q8' }).ok).toBe(false);
    expect(normalizeProfile([]).ok).toBe(false);
  });
  test('direct GGUF launch preserves paths, context, selected GPU, and uses advertised file ID', async () => {
    const bin = path.join(root, 'source/00-engine/bin');
    fs.mkdirSync(bin, { recursive: true });
    for (const name of ['llm-asm', 'asm-llm-server', 'asm-llm-gpu', 'multi-arch', 'qwen35']) {
      fs.writeFileSync(path.join(bin, name), 'ELF fixture');
      fs.chmodSync(path.join(bin, name), 0o755);
    }
    fs.writeFileSync(path.join(root, 'runtime.json'), JSON.stringify({ repository: REPOSITORY, revision: REVISION }));
    expect(runtime.serves(input()).serves).toBe(true);
    expect(runtime.verdictStale!({ filePath: model, profile: {}, verdict: runtime.serves(input()), meta })).toBe(false);
    expect(runtime.pruneProfile!({ gpu: '0', tokenizer: '/old', threads: '16' })).toEqual(['tokenizer', 'threads']);
    const plan = await runtime.spawnPlan({ ...facts(), profile: { gpu: '1', kv: 'fp16', defaultTemperature: '0.7' } }, { allocatePort: async () => 9999 });
    if (!Array.isArray(plan)) throw new Error(plan.error);
    expect(plan[0].cmd).toBe('python3');
    expect(plan[0].args).toContain(path.join(bin, 'llm-asm'));
    expect(plan[0].args).toContain('9999');
    expect(plan[0].args).toContain('16384');
    expect(plan[0].args).toContain('--serve-abi');
    expect(plan[0].args).toContain('--engine-args');
    expect(plan[0].args).not.toContain('--engine-arg');
    expect(plan[0].args).toContain('--kv-fp16');
    expect(plan[0].requestDefaults).toEqual({ temperature: 0.7 });
    expect(plan[0].args[plan[0].args.indexOf('--default-temperature')+1]).toBe('0.7');
    expect(normalizeProfile({ defaultTemperature: 3 }).ok).toBe(false);
    expect(normalizeProfile({ defaultTemperature: true }).ok).toBe(false);
    expect(runtime.tune!.candidates!({ profile: {}, meta }).map(row => row.patch?.kv)).toEqual(['fp16', 'fp32']);
    expect(plan[0].args).not.toContain('alias');
    expect(plan[0].args).not.toContain('server.py');
    expect(await runtime.resolveModelId!({ modelId: 'local/alias', modelPath: model, profile: {} })).toBe(model);
    expect(fs.existsSync(path.join(root, 'prepared'))).toBe(false);
    expect(runtime.launchTargets!()[0].target).toBe('sm86-sm89');
    expect(runtime.resolveCtx!({ requested: 131072, meta, profile: {} })).toBe(32768);
  });
  test('rejects GGUFs whose head_dim the official loader cannot load', () => {
    // Llama 3.2 1B has head_dim 64; multi-arch only supports head_dim 128.
    const llama1b = runtime.serves({ ...input(), meta: { ...meta, arch: 'llama', headDim: 64 } });
    expect(llama1b.serves).toBe(false);
    expect(llama1b.reason).toContain('head_dim 64');
    expect(llama1b.reason).toContain('head_dim 128');
    expect(runtime.serves({ ...input(), meta: { ...meta, arch: 'llama', headDim: 128 } }).serves).toBe(true);
    // The qwen35 backend supports both 128 and 256, but never 64.
    expect(runtime.serves({ ...input(), meta: { ...meta, arch: 'qwen35', headDim: 256 } }).serves).toBe(true);
    expect(runtime.serves({ ...input(), meta: { ...meta, arch: 'qwen35', headDim: 64 } }).serves).toBe(false);
  });
  test('geometry preflight mirrors the pinned official loader limits', () => {
    // Qwen3.5/3.8-27B declare embedding_length 5120; host_graph.asm caps dim at 4096.
    const qwen35_27b = officialGeometryVerdict({ arch: 'qwen35', embedding: 5120, feedForward: 17408, layers: 64, heads: 24, kvHeads: 4, headDim: 256, ropeDim: 64, ssmStateSize: 128, ssmConvKernel: 4, ssmGroupCount: 16, ssmTimeStepRank: 48 });
    expect(qwen35_27b.ok).toBe(false);
    if (!qwen35_27b.ok) {
      expect(qwen35_27b.reason).toContain('5120');
      expect(qwen35_27b.reason).toContain('4096');
    }
    // Qwen3.5-35B-A3B shape passes.
    expect(officialGeometryVerdict({
      arch: 'qwen35moe', embedding: 2048, layers: 40, heads: 16, kvHeads: 2, headDim: 256, ropeDim: 64,
      experts: 256, expertsUsed: 8, expertFeedForward: 512, expertSharedFeedForward: 512,
      ssmStateSize: 128, ssmConvKernel: 4, ssmGroupCount: 16, ssmTimeStepRank: 32,
    })).toEqual({ ok: true });
    // Multi-arch qwen3moe demands the classic 128 experts / 8 active experts / 256-aligned expert width.
    expect(officialGeometryVerdict({ arch: 'qwen3moe', embedding: 2048, layers: 48, heads: 32, kvHeads: 4, headDim: 128, experts: 256, expertsUsed: 8, expertFeedForward: 768 }).ok).toBe(false);
    expect(officialGeometryVerdict({ arch: 'qwen3moe', embedding: 2048, layers: 48, heads: 32, kvHeads: 4, headDim: 128, experts: 128, expertsUsed: 8, expertFeedForward: 768 })).toEqual({ ok: true });
    // Dense loaders require embedding/FFN multiples of 128 and head_dim 128 (checked by serves()).
    expect(officialGeometryVerdict({ arch: 'qwen3', embedding: 5136, layers: 36, heads: 32, kvHeads: 8, headDim: 128, feedForward: 12288 }).ok).toBe(false);
    expect(officialGeometryVerdict({ arch: 'qwen3', embedding: 5120, layers: 64, heads: 64, kvHeads: 8, headDim: 128, feedForward: 25600 })).toEqual({ ok: true });
    // Qwen35 dense-tail constraints: rope width, power-of-two GQA ratio, SSM constants.
    expect(officialGeometryVerdict({ arch: 'qwen35', embedding: 4096, heads: 16, kvHeads: 4, headDim: 256, ropeDim: 128, feedForward: 12288, ssmStateSize: 128, ssmConvKernel: 4, ssmGroupCount: 16, ssmTimeStepRank: 32 })).toEqual({ ok: true });
    expect(officialGeometryVerdict({ arch: 'qwen35', embedding: 4096, heads: 16, kvHeads: 4, headDim: 256, ropeDim: 64, feedForward: 12288, ssmStateSize: 64 }).ok).toBe(false);
    expect(officialGeometryVerdict({ arch: 'qwen35', embedding: 4096, heads: 12, kvHeads: 4, headDim: 256, ropeDim: 64, feedForward: 12288 }).ok).toBe(false);
  });
  test('dense and MoE Qwen3.5 use their XML bridge at metadata-limited contexts regardless of filename', async () => {
    for (const [arch, maxCtx] of [['qwen35', 4096], ['qwen35moe', 131072]] as const) {
      meta = { ...meta, arch, maxCtx };
      const ctx = runtime.resolveCtx!({ requested: 65536, meta, profile: {} });
      expect(ctx).toBe(Math.min(maxCtx, 65536));
      const plan = await runtime.spawnPlan({ ...facts(), ctx }, { allocatePort: async () => 9999 });
      if (!Array.isArray(plan)) throw new Error(plan.error);
      expect(plan[0].cmd).toBe('python3');
      expect(plan[0].args).toContain('--tool-format');
      expect(plan[0].args).toContain('qwen35');
      expect(plan[0].args).toContain(String(ctx));
      expect(plan[0].args).toContain(model);
      expect(plan[0].args).toContain(path.join(root, 'source/00-engine/bin/qwen35'));
    }
  });
  test('hybrid backend maps max-seq and requires the Qwen4 IQ4_NL PLE sidecar', async () => {
    // A minimal GGUF v3 header with one tensor info: per_layer_token_embd.weight.
    const pleGguf = (tensorType: number, name = 'per_layer_token_embd.weight', dims = [128, 160003584]): Buffer => {
      const parts: Buffer[] = [];
      const u32 = (value: number) => { const b = Buffer.alloc(4); b.writeUInt32LE(value); return b; };
      const u64 = (value: bigint) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(value); return b; };
      const str = (value: string) => { const b = Buffer.from(value, 'utf8'); return Buffer.concat([u64(BigInt(b.length)), b]); };
      parts.push(Buffer.from('GGUF'), u32(3), u64(1n), u64(0n));
      parts.push(str(name), u32(dims.length), ...dims.map(d => u64(BigInt(d))), u32(tensorType), u64(0n));
      return Buffer.concat(parts);
    };
    const qwen4Meta = {
      ...meta, arch: 'qwen4exp', headDim: 256, embedding: 2048, layers: 41, heads: 16, kvHeads: 2,
      experts: 256, expertsUsed: 8, expertFeedForward: 512, expertSharedFeedForward: 512,
      ssmStateSize: 128, ssmConvKernel: 4, ssmGroupCount: 16, ssmTimeStepRank: 32, ropeDim: 64,
    };
    const plePath = qwen4PlePath(model);
    expect(plePath).toBe(model.replace(/\.gguf$/i, '-PLE.gguf'));

    // No sidecar: refused with an actionable PLE message, not a blanket ban.
    meta = qwen4Meta;
    const qwen4 = runtime.serves(input());
    expect(qwen4.serves).toBe(false);
    expect(qwen4.family).toBe(true);
    expect(qwen4.needsSetup).toBe(true);
    expect(qwen4.reason).toContain('IQ4_NL');
    expect(qwen4.reason).toContain('Qwen4');
    expect(qwen4.reason).toContain('PLE');
    expect(runtime.build).toBeUndefined();

    // A PLE GGUF whose tensor is not IQ4_NL (type 20) is rejected before launch.
    fs.writeFileSync(plePath, pleGguf(6));
    expect(verifyPleGguf(plePath).ok).toBe(false);
    expect(runtime.serves(input()).serves).toBe(false);
    expect(runtime.serves(input()).reason).toContain('IQ4_NL');

    // The matching IQ4_NL table satisfies serves(), passes --ple-gguf, and
    // works for the Unsloth split main shard (00001-of-00002) too.
    fs.writeFileSync(plePath, pleGguf(20));
    expect(verifyPleGguf(plePath)).toEqual({ ok: true });
    expect(runtime.serves(input())).toEqual({ serves: true, family: true });
    const qwen4Plan = await runtime.spawnPlan({ ...facts(), profile: {} }, { allocatePort: async () => 9999 });
    if (!Array.isArray(qwen4Plan)) throw new Error(qwen4Plan.error);
    expect(qwen4Plan[0].args).toContain('--ple-gguf');
    expect(qwen4Plan[0].args).toContain(plePath);
    expect(qwen4Plan[0].args).toContain(path.join(root, 'source/00-engine/bin/qwen35'));
    // The facade rejects split.count=2; Qwen4 launches the official HTTP server directly.
    expect(qwen4Plan[0].args).toContain(path.join(root, 'source/00-engine/bin/asm-llm-server'));
    expect(qwen4Plan[0].args).not.toContain(path.join(root, 'source/00-engine/bin/llm-asm'));
    expect(qwen4Plan[0].args).toContain('--serve-abi');
    expect(qwen4Plan[0].args).toContain('--engine-args');
    expect(qwen4Plan[0].args).not.toContain('--engine-arg');
    expect(qwen4Plan[0].args).toContain('--model');
    expect(qwen4Plan[0].args).toContain('--template');
    expect(qwen4Plan[0].args[qwen4Plan[0].args.indexOf('--tool-format') + 1]).toBe('qwen4');

    fs.rmSync(plePath);
    const splitMain = path.join(home, 'Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf');
    const splitPle = path.join(home, 'Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf');
    fs.writeFileSync(splitMain, 'fixture');
    fs.writeFileSync(splitPle, pleGguf(20));
    expect(qwen4PlePath(splitMain)).toBe(splitPle);
    expect(runtime.serves({ modelPath: splitMain, meta: qwen4Meta, profile: {} })).toEqual({ serves: true, family: true });
    const splitPlan = await runtime.spawnPlan({ ...facts(), modelPath: splitMain, profile: {} }, { allocatePort: async () => 9999 });
    if (!Array.isArray(splitPlan)) throw new Error(splitPlan.error);
    expect(splitPlan[0].args).toContain('--ple-gguf');
    expect(splitPlan[0].args).toContain(splitPle);
    expect(splitPlan[0].args).toContain(path.join(root, 'source/00-engine/bin/asm-llm-server'));
    expect(splitPlan[0].args).not.toContain(path.join(root, 'source/00-engine/bin/llm-asm'));
    // A split model outside Qwen4 still requires merging.
    expect(runtime.serves({ modelPath: splitMain, meta: { ...meta, arch: 'qwen35' }, profile: {} }).serves).toBe(false);
    fs.rmSync(splitMain);
    fs.rmSync(splitPle);

    // Larger Unsloth quants reuse the repository's canonical IQ4_NL table in the
    // sibling UD-IQ4_XS folder; their own sidecar is Q5_1/Q8_0, which the pinned
    // loader rejects, so pairing must skip it and find the verified IQ4_NL shard.
    const repoRoot = path.join(home, 'Qwen4-35B-A3B-GGUF');
    const q5Dir = path.join(repoRoot, 'UD-Q5_K_M');
    const iqDir = path.join(repoRoot, 'UD-IQ4_XS');
    fs.mkdirSync(q5Dir, { recursive: true });
    fs.mkdirSync(iqDir, { recursive: true });
    const q5Main = path.join(q5Dir, 'Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf');
    const q5OwnPle = path.join(q5Dir, 'Qwen4-35B-A3B-UD-Q5_K_M-00002-of-00002.gguf');
    const iqPle = path.join(iqDir, 'Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf');
    fs.writeFileSync(q5Main, 'fixture');
    fs.writeFileSync(q5OwnPle, pleGguf(7));
    fs.writeFileSync(iqPle, pleGguf(20));
    expect(verifyPleGguf(q5OwnPle).ok).toBe(false);
    expect(qwen4PlePath(q5Main)).toBe(iqPle);
    expect(runtime.serves({ modelPath: q5Main, meta: qwen4Meta, profile: {} })).toEqual({ serves: true, family: true });
    const q5Plan = await runtime.spawnPlan({ ...facts(), modelPath: q5Main, profile: {} }, { allocatePort: async () => 9999 });
    if (!Array.isArray(q5Plan)) throw new Error(q5Plan.error);
    expect(q5Plan[0].args).toContain('--ple-gguf');
    expect(q5Plan[0].args).toContain(iqPle);
    fs.rmSync(q5Main);
    fs.rmSync(q5OwnPle);
    fs.rmSync(iqPle);

    meta = { ...meta, arch: 'qwen35', maxCtx: 65536, headDim: 256 };
    expect(runtime.resolveCtx!({ requested: 131072, meta, profile: {} })).toBe(65536);
    const plan = await runtime.spawnPlan({ ...facts(), profile: {} }, { allocatePort: async () => 9999 });
    if (!Array.isArray(plan)) throw new Error(plan.error);
    expect(plan[0].args).toContain(model);
    expect(plan[0].args).toContain(path.join(root, 'source/00-engine/bin/qwen35'));
    expect(plan[0].args).not.toContain('--ple-gguf');
  });
  test('declares complete familyArches, archForModelType, and child binaryNames for recognition', () => {
    expect(runtime.familyArches).toEqual([...FAMILY_ARCHES]);
    expect(archForModelType('qwen3_5')).toBe('qwen35');
    expect(archForModelType('qwen3_5_moe')).toBe('qwen35moe');
    expect(archForModelType('qwen4')).toBe('qwen4exp');
    expect(archForModelType('qwen3_moe')).toBe('qwen3moe');
    expect(archForModelType('qwen2')).toBe('qwen2');
    expect(archForModelType('llama')).toBe('llama');
    expect(archForModelType('gemma4')).toBeUndefined();
    expect(engine.binaryNames).toEqual(['llm-asm', 'llm-asm-http.py', 'asm-llm-gpu', 'asm-llm-server', 'qwen35', 'multi-arch']);
  });
  test('refuses reserved --engine-arg tokens in extraArgs', async () => {
    for (const flag of ['--engine-arg', '--engine-args']) {
      const plan = await runtime.spawnPlan(
        { ...facts(), options: { extraArgs: [flag, 'x'] } },
        { allocatePort: async () => 9999 },
      );
      expect(Array.isArray(plan)).toBe(false);
      if (!Array.isArray(plan)) expect(plan.error).toContain(flag);
    }
  });
  test('catalog has pinned direct GGUFs and no fork tokenizer/checkpoint dependencies', () => {
    for (const family of runtime.catalog!()!.families) {
      expect(family.layout.kind).toBe('gguf-inplace');
      for (const row of family.models) {
        expect(row.revision).toMatch(/^[a-f0-9]{40}$/);
        expect(row.tokenizer).toBeUndefined();
        expect(row.files.every(f => f.path.endsWith('.gguf') && /^[a-f0-9]{64}$/.test(f.sha256))).toBe(true);
      }
    }
  });
});
