import '../../../backend/tests/helpers/sandbox-home.js';
import { afterEach, describe, expect, test } from 'bun:test';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { CATALOG } from '../catalog.js';
import { refreshLlmAsmCatalog } from '../catalog-refresh.js';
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
  test('covers all official GPU backends with verified single-file and Qwen4 two-file GGUFs', () => {
    const familyIds = CATALOG.families.map(f => f.id);
    expect(familyIds).toEqual(['qwen4', 'qwen36', 'qwen35', 'qwen3moe', 'qwen3', 'deepseek-r1-qwen', 'deepseek-r1-llama', 'qwen2', 'llama']);
    const backends = new Set(CATALOG.families.map(f => backendFor(f.layout.arch)));
    expect([...backends].sort()).toEqual(['asm-llm-gpu', 'multi-arch', 'qwen35']);
    const qwen35Ids = CATALOG.families.find(f => f.id === 'qwen35')!.models.map(m => m.id);
    // Qwen3.5-27B / Qwen3.8-27B declare embedding_length 5120; the pinned
    // qwen35 loader caps embedding_length at 4096, so they cannot launch.
    expect(qwen35Ids).not.toContain('27B-Q4_K_M');
    expect(qwen35Ids).not.toContain('3.8-27B-Q8_0');

    const seen = new Set<string>();
    for (const family of CATALOG.families) {
      expect(family.models.length).toBeGreaterThan(0);
      // Quant sizes are ascending inside each model card, and cards are
      // emitted contiguously in display order (advanced-first per family).
      const rowsByRepo = new Map<string, number[]>();
      const repos = family.models.map(m => m.repo);
      for (const model of family.models) {
        const sizes = rowsByRepo.get(model.repo);
        if (sizes) sizes.push(model.downloadBytes);
        else rowsByRepo.set(model.repo, [model.downloadBytes]);
      }
      for (const sizes of rowsByRepo.values()) {
        expect(sizes).toEqual([...sizes].sort((a, b) => a - b));
      }
      expect(repos).toEqual([...new Set(repos)].flatMap(repo => Array(rowsByRepo.get(repo)!.length).fill(repo)));
      for (const model of family.models) {
        expect(model.revision).toMatch(/^[a-f0-9]{40}$/);
        const expectedFiles = family.id === 'qwen4' ? 2 : 1;
        expect(model.files).toHaveLength(expectedFiles);
        for (const file of model.files) {
          expect(file.path).toEndWith('.gguf');
          expect(file.sha256).toMatch(/^[a-f0-9]{64}$/);
          expect(file.size).toBeGreaterThan(0);
        }
        expect(model.downloadBytes).toBe(model.files.reduce((sum, file) => sum + file.size, 0));
        expect(model.tokenizer).toBeUndefined();
        const key = `${family.id}::${model.repo}::${model.files[0].path}`;
        expect(seen.has(key)).toBe(false);
        seen.add(key);
      }
    }

    // Qwen4 is the official flagship: every size is a two-file Unsloth pair
    // anchored on shard 1. Q4_K_M ships its own IQ4_NL PLE; larger quants reuse
    // the repository's canonical UD-IQ4_XS IQ4_NL table.
    const qwen4 = CATALOG.families.find(f => f.id === 'qwen4')!;
    expect(qwen4.architectures).toEqual(['qwen4exp']);
    expect(qwen4.models.map(m => m.id).sort()).toEqual([
      '35B-A3B-Q8_0',
      '35B-A3B-UD-IQ4_XS',
      '35B-A3B-UD-Q4_K_M',
      '35B-A3B-UD-Q5_K_M',
      '35B-A3B-UD-Q5_K_S',
      '35B-A3B-UD-Q5_K_XL',
      '35B-A3B-UD-Q6_K',
      '35B-A3B-UD-Q6_K_XL',
      '35B-A3B-UD-Q8_K_XL',
    ]);
    for (const model of qwen4.models) {
      expect(model.repo).toBe('unsloth/Qwen4-35B-A3B-GGUF');
      expect(model.revision).toBe('3260a77d6f04ad2a5b227b1915b6a1d148140fad');
      expect(model.files[1].role).toBe('ple');
      expect(model.files[1].sha256).toBe('419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4');
      expect(model.files[1].size).toBe(11520258240);
      expect(model.anchor).toBe(model.files[0].path);
    }
    const flagship = qwen4.models.find(m => m.id === '35B-A3B-UD-IQ4_XS')!;
    expect(flagship.files[0].path).toBe('UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf');
    expect(flagship.files[1].path).toBe('UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf');
    expect(flagship.downloadBytes).toBe(20516282464 + 11520258240);
    const q4km = qwen4.models.find(m => m.id === '35B-A3B-UD-Q4_K_M')!;
    expect(q4km.files[0].path).toBe('UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf');
    expect(q4km.files[1].path).toBe('UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf');
    expect(q4km.downloadBytes).toBe(23664328800 + 11520258240);
    const q5km = qwen4.models.find(m => m.id === '35B-A3B-UD-Q5_K_M')!;
    expect(q5km.files[1].path).toBe('UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf');
    expect(q5km.downloadBytes).toBe(27017822816 + 11520258240);

    // Qwen3.6-35B-A3B is the next-generation qwen35moe model whose geometry
    // (embedding 2048, 40 layers, head_dim 256) passes the pinned loader; all
    // ten listed K-quants have tensor types inside the host gemv whitelist.
    const qwen36 = CATALOG.families.find(f => f.id === 'qwen36')!;
    expect(qwen36.architectures).toEqual(['qwen35moe']);
    expect(qwen36.models.map(m => m.id)).toEqual([
      '35B-A3B-UD-Q4_K_S',
      '35B-A3B-UD-Q4_K_M',
      '35B-A3B-UD-Q4_K_XL',
      '35B-A3B-UD-Q5_K_S',
      '35B-A3B-UD-Q5_K_M',
      '35B-A3B-UD-Q5_K_XL',
      '35B-A3B-UD-Q6_K',
      '35B-A3B-UD-Q6_K_XL',
      '35B-A3B-Q8_0',
      '35B-A3B-UD-Q8_K_XL',
    ]);
    for (const model of qwen36.models) {
      expect(model.repo).toBe('unsloth/Qwen3.6-35B-A3B-GGUF');
      expect(model.revision).toBe('a483e9e6cbd595906af30beda3187c2663a1118c');
      expect(model.downloadBytes).toBe(model.files[0].size);
    }
    expect(backendFor(qwen36.layout.arch)).toBe('qwen35');

    // Flagship family leads, and inside a family the larger/more advanced
    // models lead while each card's quant sizes stay ascending.
    expect(CATALOG.families[0].id).toBe('qwen4');
    const qwen35 = CATALOG.families.find(f => f.id === 'qwen35')!;
    expect(qwen35.models.map(m => m.id)).toEqual([
      '35B-A3B-Q4_K_M',
      '9B-Q4_K_M', '9B-Q8_0',
      '4B-Q4_K_M', '4B-Q8_0',
      '2B-Q8_0',
      '0.8B-Q8_0',
    ]);
    const qwen3 = CATALOG.families.find(f => f.id === 'qwen3')!;
    expect(qwen3.models[0].id).toBe('32B-Q4_K_M');
    expect(qwen3.models.at(-1)!.id).toBe('0.6B-Q8_0');
  });
});

describe('llm-asm SWR catalogRefresh integration', () => {
  test('refreshes only curated seed files, including Qwen4 shard pairs, and ignores other variants', async () => {
    const tempHome = fs.mkdtempSync(path.join(os.tmpdir(), 'ocr-asm-swr-'));
    process.env.OCR_HOME = tempHome;
    const seenUrls: string[] = [];
    const seenHeaders: Array<string | null> = [];
    const seedCount = CATALOG.families.reduce((sum, family) => sum + family.models.length, 0);
    const qwen4Seed = CATALOG.families.find(f => f.id === 'qwen4')!;
    const qwen4Tree = new Map<string, { type: string; path: string; size: number; lfs: { oid: string; size: number } }>();
    for (const model of qwen4Seed.models) {
      for (const file of model.files) {
        qwen4Tree.set(file.path, {
          type: 'file',
          path: file.path,
          size: file.size,
          lfs: { oid: file.role === 'ple' ? SHA_B : SHA_A, size: file.size },
        });
      }
    }
    const qwen36Seed = CATALOG.families.find(f => f.id === 'qwen36')!;
    const qwen36Tree = new Map<string, { type: string; path: string; size: number; lfs: { oid: string; size: number } }>();
    for (const model of qwen36Seed.models) {
      for (const file of model.files) {
        qwen36Tree.set(file.path, {
          type: 'file',
          path: file.path,
          size: file.size,
          lfs: { oid: SHA_B, size: file.size },
        });
      }
    }
    // Unverified variants and sibling quants must never be added.
    for (const [pathName, size] of [
      ['UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf', 24719106144],
      ['UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf', 11520258240],
      ['engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file', 21760487616],
    ] as const) {
      qwen4Tree.set(pathName, { type: 'file', path: pathName, size, lfs: { oid: pathName.endsWith('.gguf_file') ? SHA_B : SHA_A, size } });
    }
    try {
      globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        seenUrls.push(url);
        const headers = new Headers(init?.headers);
        seenHeaders.push(headers.get('authorization'));
        if (url === 'https://hf-mirror.example/api/models/unsloth/Qwen4-35B-A3B-GGUF') {
          return new Response(JSON.stringify({ id: 'unsloth/Qwen4-35B-A3B-GGUF', sha: REV_1, createdAt: '2026-12-03T04:11:31.000Z', gguf: { architecture: 'qwen4exp' } }));
        }
        if (url === `https://hf-mirror.example/api/models/unsloth/Qwen4-35B-A3B-GGUF/tree/${REV_1}?recursive=true`) {
          return new Response(JSON.stringify([...qwen4Tree.values()]));
        }
        if (url === 'https://hf-mirror.example/api/models/unsloth/Qwen3.6-35B-A3B-GGUF') {
          return new Response(JSON.stringify({ id: 'unsloth/Qwen3.6-35B-A3B-GGUF', sha: REV_1, createdAt: '2026-04-16T04:31:31.000Z', gguf: { architecture: 'qwen35moe' } }));
        }
        if (url === `https://hf-mirror.example/api/models/unsloth/Qwen3.6-35B-A3B-GGUF/tree/${REV_1}?recursive=true`) {
          return new Response(JSON.stringify([...qwen36Tree.values()]));
        }
        if (url === 'https://hf-mirror.example/api/models/unsloth/Qwen3.5-9B-GGUF') {
          return new Response(JSON.stringify({ id: 'unsloth/Qwen3.5-9B-GGUF', sha: REV_1, createdAt: '2026-02-28T14:04:29.000Z', gguf: { architecture: 'qwen35' } }));
        }
        if (url === `https://hf-mirror.example/api/models/unsloth/Qwen3.5-9B-GGUF/tree/${REV_1}?recursive=true`) {
          return new Response(JSON.stringify([
            { type: 'file', path: 'Qwen3.5-9B-Q4_K_M.gguf', size: 5680522464, lfs: { oid: SHA_B, size: 5680522464 } },
            { type: 'file', path: 'Qwen3.5-9B-Q8_0.gguf', size: 9527502048, lfs: { oid: SHA_A, size: 9527502048 } },
            // Unverified variants in the same repo must not enter the catalog.
            { type: 'file', path: 'Qwen3.5-9B-Q6_K.gguf', size: 7000000000, lfs: { oid: SHA_A, size: 7000000000 } },
            { type: 'file', path: 'Qwen3.5-9B-UD-Q4_K_M.gguf', size: 5680522465, lfs: { oid: SHA_A, size: 5680522465 } },
            { type: 'file', path: 'Qwen3.5-122B-A10B-Q4_K_M.gguf', size: 65000000000, lfs: { oid: SHA_A, size: 65000000000 } },
            { type: 'file', path: 'mmproj-F16.gguf', size: 900000000, lfs: { oid: SHA_A, size: 900000000 } },
          ]));
        }
        if (url === 'https://hf-mirror.example/api/models/Qwen/Qwen3-0.6B-GGUF') {
          return new Response(JSON.stringify({ id: 'Qwen/Qwen3-0.6B-GGUF', sha: REV_2, createdAt: '2025-05-05T09:16:31.000Z', gguf: { architecture: 'qwen3' } }));
        }
        if (url === `https://hf-mirror.example/api/models/Qwen/Qwen3-0.6B-GGUF/tree/${REV_2}?recursive=true`) {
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
      expect(effectiveCatalog(engine)?.families.length).toBe(9);
      expect(catalogMetaFor(engine)?.source).toBe('seed');

      const refreshed = await refreshCatalogNow(engine);
      expect(refreshed).not.toBeNull();
      expect(seenUrls.some(url => url.includes('/api/models?'))).toBe(false);
      expect(seenHeaders.every(h => h === 'Bearer hf_test_token')).toBe(true);
      expect(catalogMetaFor(engine)?.source).toBe('snapshot');

      // Qwen4 pairs: every size keeps both digests, roles and anchors, ordered
      // by total download size ascending.
      const qwen4 = refreshed!.families.find(f => f.id === 'qwen4')!;
      expect(qwen4.models).toHaveLength(qwen4Seed.models.length);
      const qwen4Sizes = qwen4.models.map(m => m.downloadBytes);
      expect(qwen4Sizes).toEqual([...qwen4Sizes].sort((a, b) => a - b));
      expect(qwen4.models.map(m => m.id)).toEqual(qwen4Seed.models.map(m => m.id));
      for (const model of qwen4.models) {
        expect(model.revision).toBe(REV_1);
        expect(model.files).toHaveLength(2);
        expect(model.files[0].sha256).toBe(SHA_A);
        expect(model.files[1].sha256).toBe(SHA_B);
        expect(model.files[1].role).toBe('ple');
        expect(model.anchor).toBe(model.files[0].path);
      }
      const flagship = qwen4.models.find(m => m.id === '35B-A3B-UD-IQ4_XS')!;
      expect(flagship.files[0].path).toBe('UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf');
      expect(flagship.files[1].path).toBe('UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf');
      expect(flagship.downloadBytes).toBe(20516282464 + 11520258240);
      const q4km = qwen4.models.find(m => m.id === '35B-A3B-UD-Q4_K_M')!;
      expect(q4km.files[1].path).toBe('UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf');
      expect(q4km.downloadBytes).toBe(23664328800 + 11520258240);
      const q5km = qwen4.models.find(m => m.id === '35B-A3B-UD-Q5_K_M')!;
      expect(q5km.files[1].path).toBe('UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf');
      expect(q5km.downloadBytes).toBe(27017822816 + 11520258240);

      const qwen36 = refreshed!.families.find(f => f.id === 'qwen36')!;
      expect(qwen36.models.map(m => m.id)).toEqual(qwen36Seed.models.map(m => m.id));
      for (const model of qwen36.models) {
        expect(model.revision).toBe(REV_1);
        expect(model.files).toHaveLength(1);
        expect(model.files[0].sha256).toBe(SHA_B);
      }

      const qwen35 = refreshed!.families.find(f => f.id === 'qwen35')!;
      const qwen35Seed = CATALOG.families.find(f => f.id === 'qwen35')!;
      expect(qwen35.models.map(m => m.id)).toEqual(qwen35Seed.models.map(m => m.id));
      const nineB = qwen35.models.filter(m => m.repo === 'unsloth/Qwen3.5-9B-GGUF');
      expect(nineB.map(m => m.id).sort()).toEqual(['9B-Q4_K_M', '9B-Q8_0']);
      const q4 = nineB.find(m => m.id === '9B-Q4_K_M')!;
      expect(q4.revision).toBe(REV_1);
      expect(q4.files[0].sha256).toBe(SHA_B);
      expect(q4.files[0].size).toBe(5680522464);
      const q8 = nineB.find(m => m.id === '9B-Q8_0')!;
      expect(q8.files[0].sha256).toBe(SHA_A);
      // No discovered repo or unverified variant was added; row count equals the seed.
      expect(refreshed!.families.reduce((sum, f) => sum + f.models.length, 0)).toBe(seedCount);
      expect(refreshed!.families.flatMap(f => f.models).some(m => m.repo === 'unsloth/Qwen3.5-122B-A10B-GGUF')).toBe(false);
      expect(refreshed!.families.flatMap(f => f.models).some(m => m.repo === 'unsloth/Qwen4-35B-A3B-GGUF' && m.id === '35B-A3B-UD-Q4_K_XL')).toBe(false);

      const qwen3 = refreshed!.families.find(f => f.id === 'qwen3')!;
      expect(qwen3.models.find(m => m.repo === 'Qwen/Qwen3-0.6B-GGUF')?.revision).toBe(REV_2);
    } finally {
      fs.rmSync(tempHome, { recursive: true, force: true });
    }
  });

  test('drops a seed row when one of its pinned files disappears from the repository tree', async () => {
    const tempHome = fs.mkdtempSync(path.join(os.tmpdir(), 'ocr-asm-swr-drop-'));
    process.env.OCR_HOME = tempHome;
    try {
      globalThis.fetch = (async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url === 'https://hf-mirror.example/api/models/unsloth/Qwen4-35B-A3B-GGUF') {
          return new Response(JSON.stringify({ sha: REV_1, createdAt: '2026-12-03T04:11:31.000Z' }));
        }
        if (url === `https://hf-mirror.example/api/models/unsloth/Qwen4-35B-A3B-GGUF/tree/${REV_1}?recursive=true`) {
          // Only the main shard survived; without the IQ4_NL PLE shard the row
          // cannot be advertised as downloadable.
          return new Response(JSON.stringify([
            { type: 'file', path: 'UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf', size: 20516282464, lfs: { oid: SHA_A, size: 20516282464 } },
          ]));
        }
        return new Response('not found', { status: 404 });
      }) as typeof fetch;

      const host = {
        ocrHome: () => tempHome,
        engineInstallRoot: () => path.join(tempHome, 'engines'),
        defaultCtx: () => 8192,
        readGgufMeta: () => null,
        hfCredentials: () => ({ endpoint: 'https://hf-mirror.example' }),
      } as unknown as EngineHostSdk;

      const { engine } = createPlugin(host);
      const refreshed = await refreshCatalogNow(engine);
      expect(refreshed).not.toBeNull();
      expect(refreshed!.families.find(f => f.id === 'qwen4')).toBeUndefined();
      // Repos that answered 404 are not listed, so their pinned seed rows stay.
      expect(refreshed!.families.find(f => f.id === 'qwen35')!.models.length).toBeGreaterThan(0);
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
      expect(effectiveCatalog(engine)?.families.length).toBe(9);
    } finally {
      fs.rmSync(tempHome, { recursive: true, force: true });
    }
  });
});
