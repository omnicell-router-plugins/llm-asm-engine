import { afterAll, describe, expect, test } from 'bun:test';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { archForModelType, backendFor, createPlugin, derivedPlePath, FAMILY_ARCHES, normalizeProfile, REPOSITORY, REVISION } from '../index.js';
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
  test('declares only official source and native SASS targets; probes have no side effects', async () => {
    expect(engine.repo).toBe('alesha-pro/llm.asm');
    expect(engine.targets('linux', 'x64').map(t => [t.id, t.backend])).toEqual([['sm86-sm89', 'sass']]);
    expect(engine.targets('win32', 'x64')).toEqual([]);
    expect(engine.targets('darwin', 'arm64')).toEqual([]);
    await environment();
    expect(fs.existsSync(root)).toBe(false);
    expect(typeof runtime.build).toBe('function');
  });
  test('dispatch covers official dense, hybrid, classic MoE and Qwen4 backends', () => {
    expect(['qwen3', 'qwen35', 'qwen35moe', 'qwen4exp', 'qwen2', 'llama', 'qwen3moe'].map(backendFor)).toEqual(['asm-llm-gpu', 'qwen35', 'qwen35', 'qwen35', 'multi-arch', 'multi-arch', 'multi-arch']);
    expect(backendFor('lfm3')).toBeUndefined();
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
  test('missing official build is actionable and old profile knobs are removed', () => {
    expect(runtime.serves(input()).part?.asset).toBe('runtime');
    expect(runtime.verdictStale!({ filePath: model, profile: {}, verdict: { serves: true }, meta })).toBe(true);
    expect(normalizeProfile({ tokenizer: '/old/tokenizer.json', threads: 32 })).toEqual({ ok: true, profile: {} });
    expect(normalizeProfile({ gpu: '-1' }).ok).toBe(false);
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
  test('hybrid backend maps PLE and max-seq without aliasing the weights path', async () => {
    meta = { ...meta, arch: 'qwen4exp' };
    const missingPleVerdict = runtime.serves(input());
    expect(missingPleVerdict.serves).toBe(false);
    expect(missingPleVerdict.family).toBe(true);
    expect(missingPleVerdict.buildable).toBe(true);
    const buildSpecs = await runtime.build!({ modelId: 'qwen4', modelPath: model, meta: meta as never, profile: {} });
    expect(Array.isArray(buildSpecs)).toBe(true);
    if (!Array.isArray(buildSpecs)) throw new Error(buildSpecs.error);
    expect(buildSpecs[0].cmd).toBe('python3');
    expect(buildSpecs[0].args).toContain(derivedPlePath(model));

    // Derived sibling PLE satisfies serves() and auto-attaches in spawnPlan without manual profile.ple.
    fs.writeFileSync(derivedPlePath(model), 'DERIVED_PLE');
    expect(runtime.serves(input()).serves).toBe(true);
    const derivedPlan = await runtime.spawnPlan({ ...facts(), profile: {} }, { allocatePort: async () => 9999 });
    if (!Array.isArray(derivedPlan)) throw new Error(derivedPlan.error);
    expect(derivedPlan[0].args).toContain('--ple-gguf');
    expect(derivedPlan[0].args).toContain(derivedPlePath(model));
    fs.rmSync(derivedPlePath(model));

    const ple = path.join(home, 'PLE.gguf'); fs.writeFileSync(ple, 'PLE');
    const plan = await runtime.spawnPlan({ ...facts(), profile: { ple } }, { allocatePort: async () => 9999 });
    if (!Array.isArray(plan)) throw new Error(plan.error);
    expect(plan[0].args).toContain('--ple-gguf');
    expect(plan[0].args).toContain(ple);
    expect(plan[0].args).toContain(path.join(root, 'source/00-engine/bin/qwen35'));
    expect(runtime.resolveCtx!({ requested: 131072, meta, profile: {} })).toBe(65536);
    fs.rmSync(path.join(root, 'source/00-engine/bin/qwen35'));
    expect(runtime.serves({ ...input(), profile: { ple } }).part?.asset).toBe('runtime');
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
