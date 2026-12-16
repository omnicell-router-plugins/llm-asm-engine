import '../../../backend/tests/helpers/sandbox-home.js';
import { afterEach, describe, expect, test } from 'bun:test';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { CATALOG } from '../catalog.js';
import {
  classifyRepoFamily,
  formatCatalogModelId,
  matchSupportedGguf,
  refreshLlmAsmCatalog,
} from '../catalog-refresh.js';
import { backendFor, createPlugin } from '../index.js';
import {
  catalogMetaFor,
  effectiveCatalog,
  refreshCatalogNow,
  resetEngineCatalogStore,
} from '../../../backend/src/local/engine-catalog-store.js';
import type { EngineHostSdk } from '../../../backend/src/local/engine-runtime.js';

const SHA_A = 'a'.repeat(64);
const SHA_B = 'b'.repeat(64);
const REV_1 = '1'.repeat(40);
const REV_2 = '2'.repeat(40);

const originalFetch = globalThis.fetch;
const originalOcrHome = process.env.OCR_HOME;
afterEach(() => {
  globalThis.fetch = originalFetch;
  if (originalOcrHome === undefined) delete process.env.OCR_HOME;
  else process.env.OCR_HOME = originalOcrHome;
  resetEngineCatalogStore();
});

describe('llm-asm curated catalog seed', () => {
  test('covers all official GPU backends with verified single-file GGUFs', () => {
    const familyIds = CATALOG.families.map(f => f.id);
    expect(familyIds).toEqual(['qwen4', 'qwen35', 'qwen3moe', 'qwen3', 'deepseek-r1-qwen', 'deepseek-r1-llama', 'qwen2', 'llama']);
    const backends = new Set(CATALOG.families.map(f => backendFor(f.layout.arch)));
    expect([...backends].sort()).toEqual(['asm-llm-gpu', 'multi-arch', 'qwen35']);

    const seen = new Set<string>();
    for (const family of CATALOG.families) {
      expect(family.models.length).toBeGreaterThan(0);
      for (const model of family.models) {
        expect(model.revision).toMatch(/^[a-f0-9]{40}$/);
        expect(model.files).toHaveLength(1);
        const file = model.files[0];
        expect(file.path).toEndWith('.gguf');
        expect(file.path).not.toMatch(/-\d{5}-of-\d{5}\.gguf$/i);
        expect(file.sha256).toMatch(/^[a-f0-9]{64}$/);
        expect(model.downloadBytes).toBe(file.size);
        expect(model.tokenizer).toBeUndefined();
        const key = `${family.id}::${model.repo}::${file.path}`;
        expect(seen.has(key)).toBe(false);
        seen.add(key);
      }
    }
  });
});

describe('llm-asm HF artifact discrimination', () => {
  test('accepts valid single-file Q4_K_M / Q8_0 GGUFs with LFS digest', () => {
    expect(matchSupportedGguf({
      type: 'file',
      path: 'Qwen3.5-9B-Q4_K_M.gguf',
      size: 5680522464,
      lfs: { oid: SHA_A, size: 5680522464 },
    })).toEqual({
      path: 'Qwen3.5-9B-Q4_K_M.gguf',
      quant: 'Q4_K_M',
      size: 5680522464,
      sha256: SHA_A,
    });
    expect(matchSupportedGguf({
      type: 'file',
      path: 'qwen2.5-coder-7b-instruct-q8_0.gguf',
      size: 8098525184,
      lfs: { oid: SHA_B },
    })?.quant).toBe('Q8_0');
    expect(matchSupportedGguf({
      type: 'file',
      path: 'DeepSeek-R1-Distill-Qwen-32B-Q6_K.gguf',
      size: 26886154400,
      lfs: { oid: SHA_A },
    })?.quant).toBe('Q6_K');
  });

  test('rejects shards, subdirs, auxiliary files, unsupported quants, and missing LFS digests', () => {
    const base = { type: 'file', size: 123456, lfs: { oid: SHA_A, size: 123456 } };
    expect(matchSupportedGguf({ ...base, path: 'Qwen3-32B-Q4_K_M-00001-of-00002.gguf' })).toBeNull();
    expect(matchSupportedGguf({ ...base, path: 'Q4_K_M/Qwen4-35B-A3B-Q4_K_M.gguf' })).toBeNull();
    expect(matchSupportedGguf({ ...base, path: 'mmproj-F16.gguf' })).toBeNull();
    expect(matchSupportedGguf({ ...base, path: 'Qwen3-8B-imatrix-Q4_K_M.gguf' })).toBeNull();
    expect(matchSupportedGguf({ ...base, path: 'Qwen4-35B-A3B-PLE-Q8_0.gguf' })).toBeNull();
    expect(matchSupportedGguf({ ...base, path: 'Qwen3-8B-IQ4_XS.gguf' })).toBeNull();
    expect(matchSupportedGguf({ ...base, path: 'Qwen3-8B-Q2_K.gguf' })).toBeNull();
    expect(matchSupportedGguf({ ...base, path: 'Qwen3-8B-TQ1_0.gguf' })).toBeNull();
    expect(matchSupportedGguf({ type: 'file', path: 'Qwen3-8B-Q8_0.gguf', size: 100 })).toBeNull();
    expect(matchSupportedGguf({ type: 'file', path: 'Qwen3-8B-Q8_0.gguf', size: 0, lfs: { oid: SHA_A } })).toBeNull();
  });

  test('formats concise model ids and classifies repos into official families', () => {
    expect(formatCatalogModelId('Qwen/Qwen3-0.6B-GGUF', 'Q8_0')).toBe('0.6B-Q8_0');
    expect(formatCatalogModelId('unsloth/Qwen3.5-9B-GGUF', 'Q4_K_M')).toBe('9B-Q4_K_M');
    expect(formatCatalogModelId('bartowski/Qwen2.5-7B-Instruct-GGUF', 'Q4_K_M')).toBe('2.5-7B-Q4_K_M');
    expect(formatCatalogModelId('bartowski/Meta-Llama-3.1-8B-Instruct-GGUF', 'Q8_0')).toBe('3.1-8B-Q8_0');
    expect(formatCatalogModelId('bartowski/Llama-3.2-3B-Instruct-GGUF', 'Q4_K_M')).toBe('3.2-3B-Q4_K_M');

    expect(classifyRepoFamily('Qwen/Qwen3-4B-GGUF')).toBe('qwen3');
    expect(classifyRepoFamily('Qwen/Qwen3-30B-A3B-GGUF')).toBe('qwen3moe');
    expect(classifyRepoFamily('unsloth/Qwen3.5-9B-GGUF')).toBe('qwen35');
    expect(classifyRepoFamily('bartowski/Qwen2.5-7B-Instruct-GGUF')).toBe('qwen2');
    expect(classifyRepoFamily('bartowski/Meta-Llama-3.1-8B-Instruct-GGUF')).toBe('llama');
    expect(classifyRepoFamily('Qwen/Qwen3-VL-8B-GGUF')).toBeNull();
    expect(classifyRepoFamily('bartowski/Llama-3.2-11B-Vision-Instruct-GGUF')).toBeNull();
  });
});

describe('llm-asm SWR catalogRefresh integration', () => {
  test('discovers new single-file models via HF mirror, filters junk, and updates ADR-0056 store', async () => {
    const tempHome = fs.mkdtempSync(path.join(os.tmpdir(), 'ocr-asm-swr-'));
    process.env.OCR_HOME = tempHome;
    const seenHeaders: Array<string | null> = [];
    try {
      globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const headers = new Headers(init?.headers);
        seenHeaders.push(headers.get('authorization'));
        if (url.startsWith('https://hf-mirror.example/api/models?')) {
          if (url.includes('search=Qwen3.5-')) {
            return new Response(JSON.stringify([
              { id: 'unsloth/Qwen3.5-9B-GGUF' },
              { id: 'unsloth/Qwen3.5-122B-A10B-GGUF' },
              { id: 'unsloth/Qwen3.5-VL-7B-GGUF' },
            ]));
          }
          return new Response(JSON.stringify([]));
        }
        if (url === 'https://hf-mirror.example/api/models/unsloth/Qwen3.5-122B-A10B-GGUF') {
          return new Response(JSON.stringify({ id: 'unsloth/Qwen3.5-122B-A10B-GGUF', sha: REV_2, createdAt: '2026-04-01T00:00:00.000Z' }));
        }
        if (url === `https://hf-mirror.example/api/models/unsloth/Qwen3.5-122B-A10B-GGUF/tree/${REV_2}`) {
          return new Response(JSON.stringify([
            { type: 'file', path: 'Qwen3.5-122B-A10B-Q4_K_M.gguf', size: 65000000000, lfs: { oid: SHA_B, size: 65000000000 } },
            { type: 'file', path: 'Qwen3.5-122B-A10B-Q8_0-00001-of-00003.gguf', size: 40000000000, lfs: { oid: SHA_A } },
            { type: 'file', path: 'Qwen3.5-122B-A10B-IQ4_XS.gguf', size: 55000000000, lfs: { oid: SHA_A } },
            { type: 'file', path: 'mmproj-F16.gguf', size: 900000000, lfs: { oid: SHA_A } },
          ]));
        }
        if (url === 'https://hf-mirror.example/api/models/Qwen/Qwen3-0.6B-GGUF') {
          return new Response(JSON.stringify({ id: 'Qwen/Qwen3-0.6B-GGUF', sha: REV_1, createdAt: '2025-05-05T09:16:31.000Z' }));
        }
        if (url === `https://hf-mirror.example/api/models/Qwen/Qwen3-0.6B-GGUF/tree/${REV_1}`) {
          return new Response(JSON.stringify([
            { type: 'file', path: 'Qwen3-0.6B-Q8_0.gguf', size: 639446688, lfs: { oid: SHA_A, size: 639446688 } },
          ]));
        }
        return new Response('not found', { status: 404 });
      }) as typeof fetch;

      const host = {
        ocrHome: () => tempHome,
        engineInstallRoot: () => path.join(tempHome, 'engines'),
        defaultCtx: () => 8192,
        readGgufMeta: () => null,
        hfCredentials: () => ({ endpoint: 'https://hf-mirror.example/', token: 'hf_test_token' }),
      } as unknown as EngineHostSdk;

      const { engine } = createPlugin(host);
      expect(effectiveCatalog(engine)?.families.length).toBe(8);
      expect(catalogMetaFor(engine)?.source).toBe('seed');

      const refreshed = await refreshCatalogNow(engine);
      expect(refreshed).not.toBeNull();
      expect(seenHeaders.every(h => h === 'Bearer hf_test_token')).toBe(true);
      expect(catalogMetaFor(engine)?.source).toBe('snapshot');

      const qwen35 = refreshed!.families.find(f => f.id === 'qwen35')!;
      // Newly discovered single-file Q4_K_M is added; sharded/IQ4_XS/mmproj/VL are filtered out.
      const discovered = qwen35.models.filter(m => m.repo === 'unsloth/Qwen3.5-122B-A10B-GGUF');
      expect(discovered).toHaveLength(1);
      expect(discovered[0].id).toBe('122B-A10B-Q4_K_M');
      expect(discovered[0].files[0].sha256).toBe(SHA_B);
      // Seed repo whose probe returned 404 keeps its seed rows (per-repo fallback).
      expect(qwen35.models.some(m => m.repo === 'unsloth/Qwen3.5-9B-GGUF')).toBe(true);
      // Updated seed repo picks up refreshed revision & sha256.
      const qwen3 = refreshed!.families.find(f => f.id === 'qwen3')!;
      expect(qwen3.models.find(m => m.repo === 'Qwen/Qwen3-0.6B-GGUF')?.revision).toBe(REV_1);
    } finally {
      fs.rmSync(tempHome, { recursive: true, force: true });
    }
  });

  test('returns null on total Hub failure so stale-beats-empty keeps serving seed', async () => {
    const tempHome = fs.mkdtempSync(path.join(os.tmpdir(), 'ocr-asm-swr-fail-'));
    process.env.OCR_HOME = tempHome;
    try {
      globalThis.fetch = (async () => {
        throw new Error('network unreachable');
      }) as unknown as typeof fetch;

      const host = {
        ocrHome: () => tempHome,
        engineInstallRoot: () => path.join(tempHome, 'engines'),
        defaultCtx: () => 8192,
        readGgufMeta: () => null,
        hfCredentials: () => ({ endpoint: 'https://huggingface.co' }),
      } as unknown as EngineHostSdk;

      const { engine } = createPlugin(host);
      expect(await refreshLlmAsmCatalog(host)).toBeNull();
      expect(await refreshCatalogNow(engine)).toBeNull();
      expect(catalogMetaFor(engine)?.source).toBe('seed');
      expect(catalogMetaFor(engine)?.lastError).toBeTruthy();
      expect(effectiveCatalog(engine)?.families.length).toBe(8);
    } finally {
      fs.rmSync(tempHome, { recursive: true, force: true });
    }
  });
});
