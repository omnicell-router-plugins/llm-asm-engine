import type {
  EngineCatalog,
  EngineCatalogFamily,
  EngineCatalogModel,
  EngineHostSdk,
} from '../../backend/src/local/engine-runtime.js';
import { CATALOG } from './catalog.js';

export const SUPPORTED_CATALOG_QUANTS = ['Q4_K_M', 'Q6_K', 'Q8_0'] as const;
const SHARD_RE = /-\d{5}-of-\d{5}\.gguf$/i;
const NON_WEIGHT_RE = /(?:^|[-_.])(mmproj|imatrix|draft|ple|vision|audio|adapter|control|lora)(?:[-_.]|$)/i;
const SHA256_RE = /^[a-f0-9]{64}$/;
const REVISION_RE = /^[a-f0-9]{40}$/;

export interface DiscoveryRule {
  familyId: string;
  author: string;
  search: string;
  include?: RegExp;
  exclude?: RegExp;
}

export const DISCOVERY_RULES: readonly DiscoveryRule[] = [
  { familyId: 'qwen3', author: 'Qwen', search: 'Qwen3-', include: /-GGUF$/i, exclude: /-(?:A\d+B|VL|Omni|Embedding|Reranker|Base)/i },
  { familyId: 'qwen3', author: 'unsloth', search: 'Qwen3-', include: /-GGUF$/i, exclude: /-(?:A\d+B|VL|Omni|Embedding|Reranker|Base|1\.7B-Base)/i },
  { familyId: 'qwen3moe', author: 'Qwen', search: 'Qwen3-', include: /-A\d+B.*-GGUF$/i, exclude: /-(?:VL|Omni|Base)/i },
  { familyId: 'qwen3moe', author: 'unsloth', search: 'Qwen3-', include: /-A\d+B.*-GGUF$/i, exclude: /-(?:VL|Omni|Base)/i },
  { familyId: 'qwen4', author: 'lmstudio-community', search: 'Qwen4-', include: /-GGUF$/i, exclude: /-(?:VL|Omni|Base)/i },
  { familyId: 'qwen35', author: 'unsloth', search: 'Qwen3.5-', include: /-GGUF$/i, exclude: /-(?:VL|Omni|Base)/i },
  { familyId: 'qwen35', author: 'unsloth', search: 'Qwen3.8-', include: /-GGUF$/i, exclude: /-(?:Flash-Next|VL|Omni|Base)/i },
  { familyId: 'qwen2', author: 'bartowski', search: 'Qwen2.5-', include: /-GGUF$/i, exclude: /-(?:VL|Math|Audio|Omni|Base)/i },
  { familyId: 'qwen2', author: 'Qwen', search: 'Qwen2.5-Coder-', include: /-GGUF$/i, exclude: /-(?:VL|Base)/i },
  { familyId: 'llama', author: 'bartowski', search: 'Llama-3', include: /-GGUF$/i, exclude: /-(?:Vision|Guard|405B|Base|Distill)/i },
  { familyId: 'deepseek-r1-qwen', author: 'bartowski', search: 'DeepSeek-R1-Distill-Qwen-', include: /-GGUF$/i },
  { familyId: 'deepseek-r1-llama', author: 'bartowski', search: 'DeepSeek-R1-Distill-Llama-', include: /-GGUF$/i },
];

export interface HubTreeEntry {
  type?: string;
  path?: string;
  size?: number;
  lfs?: { oid?: string; size?: number };
}

export interface HubRepoInfo {
  id?: string;
  sha?: string;
  createdAt?: string;
  gguf?: { architecture?: string };
}

/**
 * Discriminate whether a Hub tree entry is a single-file GGUF with a
 * supported quantization and valid LFS SHA-256 digest.
 */
export function matchSupportedGguf(entry: HubTreeEntry): { path: string; quant: string; size: number; sha256: string } | null {
  if (entry.type !== 'file' || typeof entry.path !== 'string') return null;
  const filePath = entry.path;
  if (filePath.includes('/') || !filePath.toLowerCase().endsWith('.gguf')) return null;
  if (SHARD_RE.test(filePath) || NON_WEIGHT_RE.test(filePath)) return null;
  const quantMatch = filePath.match(/(?:^|[-_.])(Q4_K_M|Q6_K|Q8_0)\.gguf$/i);
  if (!quantMatch) return null;
  const quant = quantMatch[1].toUpperCase();
  const size = typeof entry.lfs?.size === 'number' && entry.lfs.size > 0 ? entry.lfs.size : entry.size;
  const sha256 = entry.lfs?.oid?.toLowerCase();
  if (typeof size !== 'number' || !Number.isFinite(size) || size <= 0) return null;
  if (!sha256 || !SHA256_RE.test(sha256)) return null;
  return { path: filePath, quant, size, sha256 };
}

/** Derive a concise catalog row id from repo name + quant (e.g. `9B-Q4_K_M`, `3.1-8B-Q8_0`). */
export function formatCatalogModelId(repo: string, quant: string): string {
  const name = repo.split('/').pop() ?? repo;
  const cleaned = name
    .replace(/-GGUF$/i, '')
    .replace(/^Meta-/i, '')
    .replace(/^(?:DeepSeek-R1-Distill-(?:Qwen|Llama)|Qwen4|Qwen3\.5|Qwen3|Qwen|Llama)-?/i, '')
    .replace(/-Instruct$/i, '');
  const base = cleaned || name.replace(/-GGUF$/i, '');
  return `${base}-${quant}`;
}

export function classifyRepoFamily(repo: string): string | null {
  for (const rule of DISCOVERY_RULES) {
    const [author] = repo.split('/');
    if (author?.toLowerCase() !== rule.author.toLowerCase()) continue;
    if (!repo.toLowerCase().includes(rule.search.toLowerCase())) continue;
    if (rule.include && !rule.include.test(repo)) continue;
    if (rule.exclude && rule.exclude.test(repo)) continue;
    return rule.familyId;
  }
  return null;
}

async function fetchJson<T>(url: string, headers: Record<string, string>, signal?: AbortSignal): Promise<T> {
  const response = await fetch(url, { headers, signal });
  if (!response.ok) throw new Error(`Hub HTTP ${response.status} for ${url}`);
  return (await response.json()) as T;
}

async function mapWithConcurrency<T, R>(items: T[], limit: number, fn: (item: T) => Promise<R>): Promise<R[]> {
  const results: R[] = new Array(items.length);
  let cursor = 0;
  async function worker() {
    while (cursor < items.length) {
      const index = cursor++;
      results[index] = await fn(items[index]);
    }
  }
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, worker));
  return results;
}

const DIRECTLY_RUNNABLE_ARCHES = new Set(['qwen3', 'qwen35', 'qwen35moe', 'qwen4exp', 'qwen3moe', 'qwen2', 'llama']);

async function inspectRepoModels(
  repo: string,
  endpoint: string,
  headers: Record<string, string>,
  signal?: AbortSignal,
): Promise<EngineCatalogModel[] | null> {
  try {
    const info = await fetchJson<HubRepoInfo>(`${endpoint}/api/models/${repo}`, headers, signal);
    if (!info.sha || !REVISION_RE.test(info.sha)) return null;
    if (info.gguf?.architecture && !DIRECTLY_RUNNABLE_ARCHES.has(info.gguf.architecture)) return [];
    const tree = await fetchJson<HubTreeEntry[]>(`${endpoint}/api/models/${repo}/tree/${info.sha}`, headers, signal);
    if (!Array.isArray(tree)) return null;
    const rows: EngineCatalogModel[] = [];
    for (const entry of tree) {
      const matched = matchSupportedGguf(entry);
      if (!matched) continue;
      rows.push({
        id: formatCatalogModelId(repo, matched.quant),
        about: `${repo.split('/').pop()?.replace(/-GGUF$/i, '') ?? repo}, ${matched.quant}`,
        repo,
        revision: info.sha,
        ...(info.createdAt ? { createdAt: info.createdAt } : {}),
        files: [{ path: matched.path, size: matched.size, sha256: matched.sha256 }],
        downloadBytes: matched.size,
        requires: ['nvidia'],
        vendor: false,
      });
    }
    return rows;
  } catch (err) {
    if (signal?.aborted) throw err;
    return null;
  }
}

function paramBillions(id: string): number {
  const m = id.match(/(\d+(?:\.\d+)?)B/i);
  return m ? Number(m[1]) : 0;
}

function quantRank(id: string): number {
  if (/Q8_0/i.test(id)) return 3;
  if (/Q6_K/i.test(id)) return 2;
  if (/Q4_K_M/i.test(id)) return 1;
  return 0;
}

/** Sort most advanced / largest models first (parameter count desc, createdAt desc, quant precision desc). */
export function compareCatalogModelsDesc(a: EngineCatalogModel, b: EngineCatalogModel): number {
  const sizeDiff = paramBillions(b.id) - paramBillions(a.id);
  if (sizeDiff !== 0) return sizeDiff;
  const timeDiff = (b.createdAt ?? '').localeCompare(a.createdAt ?? '');
  if (timeDiff !== 0) return timeDiff;
  const quantDiff = quantRank(b.id) - quantRank(a.id);
  if (quantDiff !== 0) return quantDiff;
  return b.downloadBytes - a.downloadBytes;
}

export async function refreshLlmAsmCatalog(
  host: Pick<EngineHostSdk, 'hfCredentials'>,
  opts: { signal?: AbortSignal; seed?: EngineCatalog } = {},
): Promise<EngineCatalog | null> {
  const seed = opts.seed ?? CATALOG;
  const { endpoint, token } = host.hfCredentials();
  const base = endpoint.replace(/\/+$/, '');
  const headers: Record<string, string> = {
    Accept: 'application/json',
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
  };

  // Collect candidate repos per family: start from seed repos, then supplement via controlled HF queries.
  const reposByFamily = new Map<string, Set<string>>();
  for (const family of seed.families) {
    reposByFamily.set(family.id, new Set(family.models.map(m => m.repo)));
  }

  let anyDiscoveryOk = false;
  await mapWithConcurrency([...DISCOVERY_RULES], 3, async rule => {
    const params = new URLSearchParams({
      author: rule.author,
      search: rule.search,
      filter: 'gguf',
      sort: 'downloads',
      direction: '-1',
      limit: '12',
    });
    try {
      const hits = await fetchJson<HubRepoInfo[]>(`${base}/api/models?${params}`, headers, opts.signal);
      if (!Array.isArray(hits)) return;
      anyDiscoveryOk = true;
      const bucket = reposByFamily.get(rule.familyId);
      if (!bucket) return;
      for (const hit of hits) {
        if (!hit.id) continue;
        if (rule.include && !rule.include.test(hit.id)) continue;
        if (rule.exclude && rule.exclude.test(hit.id)) continue;
        bucket.add(hit.id);
      }
    } catch (err) {
      if (opts.signal?.aborted) throw err;
    }
  });

  const allRepos = [...new Set([...reposByFamily.values()].flatMap(set => [...set]))];
  let successfulInspects = 0;
  const repoRows = new Map<string, EngineCatalogModel[]>();

  await mapWithConcurrency(allRepos, 4, async repo => {
    const rows = await inspectRepoModels(repo, base, headers, opts.signal);
    if (rows !== null) {
      successfulInspects++;
      if (rows.length > 0) repoRows.set(repo, rows);
    }
  });

  // If the Hub was completely unreachable, signal failure so the store keeps the previous snapshot/seed.
  if (!anyDiscoveryOk && successfulInspects === 0) return null;

  const families: EngineCatalogFamily[] = seed.families.map(family => {
    const seedByKey = new Map(family.models.map(m => [`${m.repo}::${m.files[0]?.path}`, m]));
    const merged = new Map<string, EngineCatalogModel>();
    const repos = reposByFamily.get(family.id) ?? new Set<string>();

    for (const repo of repos) {
      const fresh = repoRows.get(repo);
      if (fresh) {
        for (const row of fresh) {
          const key = `${row.repo}::${row.files[0]?.path}`;
          const prev = seedByKey.get(key);
          // Preserve curated description when the seed already knows this exact file.
          merged.set(key, prev ? { ...row, id: prev.id, about: prev.about } : row);
        }
      } else {
        // Per-repo fallback: keep seed rows if this single repo probe failed.
        for (const [key, model] of seedByKey) {
          if (model.repo === repo) merged.set(key, model);
        }
      }
    }

    return {
      ...family,
      models: [...merged.values()].sort(compareCatalogModelsDesc),
    };
  });

  return {
    version: `official-sass-swr-${new Date().toISOString().slice(0, 10)}`,
    families,
  };
}
