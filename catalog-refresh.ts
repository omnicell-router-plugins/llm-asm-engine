import type {
  EngineCatalog,
  EngineCatalogFamily,
  EngineCatalogFile,
  EngineCatalogModel,
  EngineHostSdk,
} from '../../backend/src/local/engine-runtime.js';
import { CATALOG, sortCatalogModels } from './catalog.js';

const SHA256_RE = /^[a-f0-9]{64}$/;
const REVISION_RE = /^[a-f0-9]{40}$/;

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

interface RepoProbe {
  /** Freshly verified seed rows (empty when the repo could not be listed). */
  rows: EngineCatalogModel[];
  /** The Hub answered (even with an HTTP error) rather than failing the network. */
  reached: boolean;
  /** The repository tree was read; a seed file missing from it is gone. */
  listed: boolean;
}

/** Rebuild one seed file from the live tree entry, preserving its role. */
function freshSeedFile(entry: HubTreeEntry | undefined, seed: EngineCatalogFile): EngineCatalogFile | null {
  if (!entry || entry.type !== 'file') return null;
  const size = typeof entry.lfs?.size === 'number' && entry.lfs.size > 0 ? entry.lfs.size : entry.size;
  const sha256 = entry.lfs?.oid?.toLowerCase();
  if (typeof size !== 'number' || !Number.isFinite(size) || size <= 0) return null;
  if (!sha256 || !SHA256_RE.test(sha256)) return null;
  return {
    path: seed.path,
    size,
    sha256,
    ...(seed.role ? { role: seed.role } : {}),
  };
}

/**
 * Re-validate the curated seed models for ONE repository. Every seed file is
 * matched by its exact path; any other file the repository may contain (new
 * quant recipes, dynamic/UD variants, MTP drafts, auxiliary GGUFs) is
 * deliberately ignored. The official loaders impose strict geometry and
 * tensor-type limits, and unverified files have already produced unusable
 * rows (27B with embedding 5120 > 4096, 1B head_dim 64, Qwen3.6/Qwen3.8 files
 * classified under the wrong family).
 */
async function inspectSeedRepo(
  repo: string,
  seeds: EngineCatalogModel[],
  endpoint: string,
  headers: Record<string, string>,
  signal?: AbortSignal,
): Promise<RepoProbe> {
  let reached = false;
  try {
    const info = await fetchJson<HubRepoInfo>(`${endpoint}/api/models/${repo}`, headers, signal);
    reached = true;
    if (!info.sha || !REVISION_RE.test(info.sha)) return { rows: [], reached, listed: false };
    // recursive=true: Qwen4's shard pair lives under UD-IQ4_XS/, and a non-recursive
    // tree would omit those entries and silently drop the flagship row.
    const tree = await fetchJson<HubTreeEntry[]>(`${endpoint}/api/models/${repo}/tree/${info.sha}?recursive=true`, headers, signal);
    if (!Array.isArray(tree)) return { rows: [], reached, listed: false };
    const byPath = new Map<string, HubTreeEntry>();
    for (const entry of tree) {
      if (entry && typeof entry.path === 'string') byPath.set(entry.path.replace(/\\/g, '/'), entry);
    }
    const rows: EngineCatalogModel[] = [];
    for (const seed of seeds) {
      const files: EngineCatalogFile[] = [];
      let complete = true;
      for (const seedFile of seed.files) {
        const fresh = freshSeedFile(byPath.get(seedFile.path.replace(/\\/g, '/')), seedFile);
        if (!fresh) { complete = false; break; }
        files.push(fresh);
      }
      if (!complete) continue;
      // The PLE table is matched by role and fetched together with the main
      // shard: the catalog pins both files and verifies each digest.
      const downloadBytes = files.reduce((sum, file) => sum + file.size, 0);
      const createdAt = info.createdAt ?? seed.createdAt;
      rows.push({
        id: seed.id,
        about: seed.about,
        repo,
        revision: info.sha,
        ...(createdAt ? { createdAt } : {}),
        files,
        ...(seed.anchor ? { anchor: seed.anchor } : {}),
        downloadBytes,
        ...(seed.requires ? { requires: seed.requires } : {}),
        vendor: false,
      });
    }
    return { rows, reached, listed: true };
  } catch (err) {
    if (signal?.aborted) throw err;
    // An HTTP error still proves the Hub was reachable; a thrown network
    // failure does not, so a total outage keeps the previous snapshot.
    if (err instanceof Error && err.message.startsWith('Hub HTTP')) reached = true;
    return { rows: [], reached, listed: false };
  }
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

  // Seed-only refresh: re-read revisions/digests for every verified catalog
  // file without advertising arbitrary repositories discovered on the Hub.
  const seedsByRepo = new Map<string, EngineCatalogModel[]>();
  for (const family of seed.families) {
    for (const model of family.models) {
      if (model.files.length === 0) continue;
      const bucket = seedsByRepo.get(model.repo);
      if (bucket) bucket.push(model);
      else seedsByRepo.set(model.repo, [model]);
    }
  }

  const repoProbes = new Map<string, RepoProbe>();
  let hubReached = false;
  await mapWithConcurrency([...seedsByRepo.keys()], 4, async repo => {
    const probe = await inspectSeedRepo(repo, seedsByRepo.get(repo)!, base, headers, opts.signal);
    if (probe.reached) hubReached = true;
    repoProbes.set(repo, probe);
  });

  // If every seed repo probe failed at the network level, keep the previous
  // snapshot/seed rather than persisting an empty catalog.
  if (!hubReached) return null;

  const families: EngineCatalogFamily[] = seed.families.map(family => {
    const models: EngineCatalogModel[] = [];
    for (const model of family.models) {
      const probe = repoProbes.get(model.repo);
      if (probe?.listed) {
        // The tree was read: keep only rows whose pinned files all still
        // exist with valid digests (a vanished file is not advertised).
        const fresh = probe.rows.find(row => row.id === model.id
          && row.files.length === model.files.length
          && row.files.every((file, index) => file.path === model.files[index].path));
        if (fresh) models.push(fresh);
      } else {
        // Repository unreachable: keep the pinned seed row (stale beats empty).
        models.push(model);
      }
    }
    return { ...family, models: sortCatalogModels(models) };
  }).filter(family => family.models.length > 0);

  return {
    version: `official-sass-swr-${new Date().toISOString().slice(0, 10)}`,
    families,
  };
}
