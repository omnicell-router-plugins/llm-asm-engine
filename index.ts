import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { EngineDef } from '../../backend/src/local/engines.js';
import type { GgufMeta } from '../../backend/src/local/gguf.js';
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
const toolServer = fileURLToPath(new URL('./llm-asm-http.py', import.meta.url));
const supported = () => process.platform === 'linux' && process.arch === 'x64' && !fs.existsSync('/dev/dxg');
const BINARIES = ['llm-asm', 'asm-llm-server', 'asm-llm-gpu', 'qwen35', 'multi-arch'];
const TARGET = 'sm86-sm89';
export const BUILD_TOOLS = ['git', 'make', 'nasm', 'ld', 'python3', 'awk'] as const;
const BUILD_TOOL_PACKAGES: Record<(typeof BUILD_TOOLS)[number], string> = {
  git: 'git', make: 'make', nasm: 'nasm', ld: 'binutils', python3: 'python3', awk: 'gawk',
};

export type BuildPackageManager = 'apt' | 'dnf' | 'yum' | 'pacman' | 'apk' | 'zypper' | 'unknown';
export interface BuildDistro {
  manager: BuildPackageManager;
  id: string;
}

const DEBIAN_FAMILY = ['debian', 'ubuntu', 'linuxmint', 'pop', 'raspbian', 'kali', 'elementary', 'zorin', 'deepin', 'devuan'];
const RHEL_FAMILY = ['rhel', 'redhat', 'centos', 'fedora', 'rocky', 'almalinux', 'ol', 'amzn', 'oracle', 'scientific', 'cloudlinux'];
const ARCH_FAMILY = ['arch', 'manjaro', 'endeavouros', 'garuda', 'artix'];
const SUSE_FAMILY = ['suse', 'opensuse', 'opensuse-leap', 'opensuse-tumbleweed', 'sles', 'sled'];
const ALPINE_FAMILY = ['alpine'];
const PACKAGE_NAME_OVERRIDES: Partial<Record<BuildPackageManager, Record<string, string>>> = {
  pacman: { python3: 'python' },
};

/** Check whether an executable exists on PATH without spawning anything. */
export function executableOnPath(tool: string, pathValue = process.env.PATH ?? ''): boolean {
  const dirs = pathValue.split(path.delimiter).filter(Boolean);
  return dirs.some(dir => {
    try { fs.accessSync(path.join(dir, tool), fs.constants.X_OK); return true; } catch { return false; }
  });
}

/** Linux build prerequisites looked up on PATH (read-only, no spawn). */
export function missingBuildTools(pathValue = process.env.PATH ?? ''): string[] {
  return BUILD_TOOLS.filter(tool => !executableOnPath(tool, pathValue));
}

export function parseOsRelease(content: string): Record<string, string> {
  const fields: Record<string, string> = {};
  for (const raw of content.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line || line.startsWith('#')) continue;
    const eq = line.indexOf('=');
    if (eq <= 0) continue;
    const key = line.slice(0, eq).trim();
    let value = line.slice(eq + 1).trim();
    if (value.length >= 2 && value.startsWith('"') && value.endsWith('"')) value = value.slice(1, -1);
    else if (value.length >= 2 && value.startsWith("'") && value.endsWith("'")) value = value.slice(1, -1);
    fields[key] = value;
  }
  return fields;
}

export interface DistroProbe {
  /** Contents of /etc/os-release; read from disk when omitted. */
  osRelease?: string;
  /** Predicate for installed binaries; PATH lookup when omitted. */
  hasBinary?: (name: string) => boolean;
}

/** Resolve the native package manager from os-release facts, falling back to
 *  whichever package-manager binary is actually present on PATH. */
export function detectBuildDistro(probe: DistroProbe = {}): BuildDistro {
  let osRelease = probe.osRelease;
  if (osRelease === undefined) {
    try { osRelease = fs.readFileSync('/etc/os-release', 'utf8'); } catch { osRelease = undefined; }
  }
  const hasBinary = probe.hasBinary ?? ((name: string) => executableOnPath(name));
  const fields = osRelease ? parseOsRelease(osRelease) : {};
  const id = (fields.ID ?? '').toLowerCase();
  const tokens = new Set([id, ...(fields.ID_LIKE ?? '').toLowerCase().split(/\s+/)].filter(Boolean));
  const inFamily = (family: string[]) => family.some(name => tokens.has(name));
  if (inFamily(DEBIAN_FAMILY)) return { manager: 'apt', id };
  if (inFamily(RHEL_FAMILY)) return { manager: hasBinary('dnf') ? 'dnf' : 'yum', id };
  if (inFamily(ARCH_FAMILY)) return { manager: 'pacman', id };
  if (inFamily(ALPINE_FAMILY)) return { manager: 'apk', id };
  if (inFamily(SUSE_FAMILY)) return { manager: 'zypper', id };
  if (hasBinary('apt-get')) return { manager: 'apt', id };
  if (hasBinary('dnf')) return { manager: 'dnf', id };
  if (hasBinary('yum')) return { manager: 'yum', id };
  if (hasBinary('pacman')) return { manager: 'pacman', id };
  if (hasBinary('apk')) return { manager: 'apk', id };
  if (hasBinary('zypper')) return { manager: 'zypper', id };
  return { manager: 'unknown', id };
}

/** Operator-facing install command for the missing prerequisites, phrased for
 *  the host distribution's package manager (Ubuntu/Debian, CentOS/RHEL, ...). */
export function installBuildToolsHint(tools: readonly string[], distro: Pick<BuildDistro, 'manager'> = detectBuildDistro()): string {
  const overrides = PACKAGE_NAME_OVERRIDES[distro.manager] ?? {};
  const packages = [...new Set(tools.map(tool => overrides[tool] ?? BUILD_TOOL_PACKAGES[tool as (typeof BUILD_TOOLS)[number]] ?? tool))];
  const names = packages.join(' ');
  switch (distro.manager) {
    case 'apt': return `apt-get install -y ${names}`;
    case 'dnf': return `dnf install -y ${names}`;
    case 'yum': return `yum install -y ${names}`;
    case 'pacman': return `pacman -S --noconfirm ${names}`;
    case 'apk': return `apk add --no-cache ${names}`;
    case 'zypper': return `zypper install -y ${names}`;
    default: return `install these packages with your system package manager: ${names}`;
  }
}

export type ToolFormat = 'qwen3' | 'qwen35' | 'qwen4';
export type ArchBackend = 'asm-llm-gpu' | 'qwen35' | 'multi-arch';
export interface ArchSpec {
  backend: ArchBackend;
  toolFormat?: ToolFormat;
  template: 'chatml' | 'llama3' | 'qwen3';
  ctxCap: number;
  /** Qwen4: IQ4_NL PLE sidecar required via --ple-gguf. */
  ple?: boolean;
  /** Qwen4: launch asm-llm-server directly (the facade rejects split.count>1). */
  direct?: boolean;
}

/**
 * Single table of every officially served architecture: backend binary, tool
 * dialect handed to the HTTP adapter, chat template name, context cap and
 * Qwen4-specific launch facts. Dispatch helpers and FAMILY_ARCHES read this
 * table, so a new family is one row rather than scattered conditionals.
 */
export const ARCH_SPECS: Record<string, ArchSpec> = {
  qwen3: { backend: 'asm-llm-gpu', toolFormat: 'qwen3', template: 'qwen3', ctxCap: 32768 },
  qwen35: { backend: 'qwen35', toolFormat: 'qwen35', template: 'chatml', ctxCap: 65536 },
  qwen35moe: { backend: 'qwen35', toolFormat: 'qwen35', template: 'chatml', ctxCap: 65536 },
  qwen4exp: { backend: 'qwen35', toolFormat: 'qwen4', template: 'chatml', ctxCap: 65536, ple: true, direct: true },
  qwen3moe: { backend: 'multi-arch', template: 'qwen3', ctxCap: 32768 },
  qwen2: { backend: 'multi-arch', template: 'chatml', ctxCap: 32768 },
  llama: { backend: 'multi-arch', template: 'llama3', ctxCap: 32768 },
};

export const FAMILY_ARCHES = Object.keys(ARCH_SPECS);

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
  if (typeof modelType !== 'string') return undefined;
  const key = modelType.toLowerCase();
  return Object.prototype.hasOwnProperty.call(MODEL_TYPE_TO_ARCH, key) ? MODEL_TYPE_TO_ARCH[key] : undefined;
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

/** Architecture dispatch mirrors the official CLI; the table is the truth. */
export function archSpec(arch: string | undefined): ArchSpec | undefined {
  return typeof arch === 'string' && Object.prototype.hasOwnProperty.call(ARCH_SPECS, arch)
    ? ARCH_SPECS[arch]
    : undefined;
}

export function backendFor(arch: string | undefined): ArchBackend | undefined {
  return archSpec(arch)?.backend;
}

export function toolFormatFor(arch: string | undefined): ToolFormat | undefined {
  return archSpec(arch)?.toolFormat;
}

export function ctxCapFor(arch: string | undefined): number {
  return archSpec(arch)?.ctxCap ?? 32768;
}

const PLE_TENSOR_NAME = 'per_layer_token_embd.weight';
const GGUF_SCALAR_BYTES: Record<number, number> = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };

class PleHeaderReader {
  private offset = 0;
  constructor(private readonly buffer: Buffer) {}
  private ensure(bytes: number): void {
    if (this.offset + bytes > this.buffer.length) throw new Error('truncated GGUF header');
  }
  u32(): number {
    this.ensure(4);
    const value = this.buffer.readUInt32LE(this.offset);
    this.offset += 4;
    return value;
  }
  u64(): bigint {
    this.ensure(8);
    const value = this.buffer.readBigUInt64LE(this.offset);
    this.offset += 8;
    return value;
  }
  skip(bytes: number): void {
    this.ensure(bytes);
    this.offset += bytes;
  }
  string(): string {
    const length = this.u64();
    if (length > BigInt(this.buffer.length)) throw new Error('truncated GGUF header');
    const size = Number(length);
    this.ensure(size);
    const value = this.buffer.toString('utf8', this.offset, this.offset + size);
    this.offset += size;
    return value;
  }
}

/**
 * The official qwen35-moe/gguf_qwen35.asm parser (`gg_parse_ple_mem`) opens
 * the PLE GGUF beside the main Qwen4 shard and requires
 * `per_layer_token_embd.weight` to be IQ4_NL (GGML type 20) with a 32-aligned
 * row width. Anything else ends in fail_gguf, so the plugin verifies the
 * header before offering a launch.
 */
export function verifyPleGguf(filePath: string): { ok: true } | { ok: false; reason: string } {
  let fd: number;
  try { fd = fs.openSync(filePath, 'r'); } catch { return { ok: false, reason: 'file not found' }; }
  try {
    const stat = fs.fstatSync(fd);
    if (!stat.isFile() || stat.size < 24) return { ok: false, reason: 'not a GGUF file' };
    const head = Buffer.alloc(Math.min(4 * 1024 * 1024, stat.size));
    const read = fs.readSync(fd, head, 0, head.length, 0);
    const reader = new PleHeaderReader(head.subarray(0, read));
    try {
      if (reader.u32() !== 0x46554747) return { ok: false, reason: 'not a GGUF file' };
      const version = reader.u32();
      if (version < 2 || version > 3) return { ok: false, reason: `unsupported GGUF version ${version}` };
      const tensorCountBig = reader.u64();
      const metaCountBig = reader.u64();
      if (tensorCountBig <= 0n || tensorCountBig > 65536n || metaCountBig > 65536n) return { ok: false, reason: 'invalid GGUF header' };
      const tensorCount = Number(tensorCountBig);
      const metaCount = Number(metaCountBig);
      for (let i = 0; i < metaCount; i++) {
        reader.string();
        const type = reader.u32();
        if (type === 8) { reader.string(); continue; }
        if (type === 9) {
          const element = reader.u32();
          const countBig = reader.u64();
          if (countBig > 10_000_000n) return { ok: false, reason: 'invalid GGUF metadata array' };
          const count = Number(countBig);
          if (element === 8) {
            for (let j = 0; j < count; j++) reader.string();
            continue;
          }
          if (element === 9) return { ok: false, reason: 'nested GGUF arrays are unsupported' };
          const width = GGUF_SCALAR_BYTES[element];
          if (!width) return { ok: false, reason: `unsupported GGUF metadata type ${element}` };
          reader.skip(width * count);
          continue;
        }
        const width = GGUF_SCALAR_BYTES[type];
        if (!width) return { ok: false, reason: `unsupported GGUF metadata type ${type}` };
        reader.skip(width);
      }
      for (let i = 0; i < tensorCount; i++) {
        const name = reader.string();
        const rank = reader.u32();
        if (rank > 4) return { ok: false, reason: 'invalid GGUF tensor rank' };
        const dims: bigint[] = [];
        for (let d = 0; d < rank; d++) dims.push(reader.u64());
        const type = reader.u32();
        reader.u64(); // data offset
        if (name !== PLE_TENSOR_NAME) continue;
        if (type !== 20) return { ok: false, reason: `${PLE_TENSOR_NAME} is GGML type ${type}, not IQ4_NL (type 20)` };
        if (rank !== 2 || dims[0] <= 0n || dims[0] % 32n !== 0n) return { ok: false, reason: `${PLE_TENSOR_NAME} has a row width IQ4_NL cannot store` };
        return { ok: true };
      }
      return { ok: false, reason: `${PLE_TENSOR_NAME} was not found in the GGUF` };
    } catch (err) {
      return { ok: false, reason: err instanceof Error ? err.message : 'invalid GGUF header' };
    }
  } finally {
    try { fs.closeSync(fd); } catch { /* a failed close changes nothing */ }
  }
}

/** Path of the IQ4_NL PLE sidecar for a Qwen4 main shard. */
export function qwen4PlePath(modelPath: string, profile: Record<string, string> = {}): string {
  if (profile.ple) return profile.ple;
  // Unsloth's UD quants split Qwen4 into 00001-of-00002 (all weights) and
  // 00002-of-00002 (the PLE table only).
  const split = modelPath.match(/^(.*)-00001-of-(\d{5})\.gguf$/i);
  if (!split) return modelPath.replace(/\.gguf$/i, '-PLE.gguf');
  const direct = `${split[1]}-00002-of-${split[2]}.gguf`;
  if (verifyPleGguf(direct).ok) return direct;
  // Larger quants ship a Q5_1/Q8_0 PLE sidecar, which the pinned
  // `gg_parse_ple_mem` rejects because it accepts only IQ4_NL (type 20). The
  // catalog pairs those main shards with the repository's canonical IQ4_NL
  // table in the UD-IQ4_XS folder, so look for a verified sibling shard.
  const repoDir = path.dirname(path.dirname(split[1]));
  const sidecar = new RegExp(`-00002-of-${split[2]}\\.gguf$`, 'i');
  try {
    for (const entry of fs.readdirSync(repoDir).sort()) {
      const dir = path.join(repoDir, entry);
      let names: string[];
      try {
        if (!fs.statSync(dir).isDirectory()) continue;
        names = fs.readdirSync(dir).sort();
      } catch {
        continue;
      }
      for (const name of names) {
        if (!sidecar.test(name)) continue;
        const candidate = path.join(dir, name);
        if (verifyPleGguf(candidate).ok) return candidate;
      }
    }
  } catch {
    // No sibling tree on disk: return the deterministic path so the caller's
    // verification reports the missing sidecar.
  }
  return direct;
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
  if (input.kv != null && input.kv !== '') {
    if (!['fp16', 'fp32'].includes(String(input.kv))) return { ok: false, code: 'kv-precision', error: 'KV precision must be fp16 or fp32' };
    profile.kv = String(input.kv);
  }
  if (input.ple != null && input.ple !== '') {
    if (typeof input.ple !== 'string' || !path.isAbsolute(input.ple) || input.ple.includes('\0')) return { ok: false, code: 'ple-path', error: 'PLE GGUF must be an absolute file path' };
    profile.ple = input.ple;
  }
  return { ok: true, profile };
}

/**
 * Geometry limits enforced by the pinned official loaders (00-engine commit
 * 1e322b3a): `kernels/sm86/{dense,multi-arch}/gguf_loader.asm` and
 * `kernels/sm86/qwen35-moe/host_graph.asm`. Fields absent from the metadata
 * are skipped so synthetic test fixtures and partial reads stay usable.
 */
export function officialGeometryVerdict(meta: Partial<GgufMeta> | undefined): { ok: true } | { ok: false; reason: string } {
  const arch = meta?.arch;
  const backend = backendFor(arch);
  if (!arch || !backend) return { ok: true };
  const fail = (reason: string) => ({ ok: false as const, reason });
  const dim = meta.embedding;
  const layers = meta.layers;
  const heads = meta.heads;
  const kv = meta.kvHeads;
  const headDim = meta.headDim;

  if (backend !== 'qwen35') {
    // dense / multi-arch loaders (identical shape gates).
    if (dim != null && (!Number.isInteger(dim) || dim <= 0 || dim > 16384 || dim % 128 !== 0)) {
      return fail(`Official ${backend} loader requires embedding_length to be a multiple of 128 in 1..16384 (this GGUF declares ${dim})`);
    }
    if (layers != null && (!Number.isInteger(layers) || layers < 1 || layers > 128)) {
      return fail(`Official ${backend} loader supports 1..128 layers (this GGUF declares ${layers})`);
    }
    if (heads != null && (!Number.isInteger(heads) || heads < 1 || heads > 256)) {
      return fail(`Official ${backend} loader supports 1..256 attention heads (this GGUF declares ${heads})`);
    }
    if (kv != null && (!Number.isInteger(kv) || kv < 1 || kv > 128)) {
      return fail(`Official ${backend} loader supports 1..128 KV heads (this GGUF declares ${kv})`);
    }
    if (heads != null && kv != null && heads % kv !== 0) {
      return fail(`Official ${backend} loader requires attention heads (${heads}) to be divisible by KV heads (${kv})`);
    }
    if (arch === 'qwen3moe') {
      if (meta.experts !== 128) return fail(`Official multi-arch qwen3moe loader supports exactly 128 experts (this GGUF declares ${meta.experts ?? 'none'})`);
      if (meta.expertsUsed !== 8) return fail(`Official multi-arch qwen3moe loader supports exactly 8 active experts (this GGUF declares ${meta.expertsUsed ?? 'none'})`);
      if (meta.feedForward != null && (!Number.isInteger(meta.feedForward) || meta.feedForward <= 0 || meta.feedForward > 131072)) {
        return fail(`Official multi-arch loader requires feed_forward_length in 1..131072 (this GGUF declares ${meta.feedForward})`);
      }
      if (meta.expertFeedForward != null && (!Number.isInteger(meta.expertFeedForward) || meta.expertFeedForward <= 0 || meta.expertFeedForward > 8192 || meta.expertFeedForward % 256 !== 0)) {
        return fail(`Official multi-arch qwen3moe loader requires expert_feed_forward_length to be a multiple of 256 in 1..8192 (this GGUF declares ${meta.expertFeedForward})`);
      }
    } else {
      if (meta.feedForward != null && (!Number.isInteger(meta.feedForward) || meta.feedForward <= 0 || meta.feedForward > 131072 || meta.feedForward % 128 !== 0)) {
        return fail(`Official ${backend} loader requires feed_forward_length to be a multiple of 128 in 1..131072 (this GGUF declares ${meta.feedForward})`);
      }
    }
    return { ok: true };
  }

  // qwen35 backend (qwen35 / qwen35moe).
  if (dim != null && (!Number.isInteger(dim) || dim < 32 || dim > 4096 || dim % 32 !== 0)) {
    return fail(`Official qwen35 loader requires embedding_length to be a multiple of 32 in 32..4096 (this GGUF declares ${dim}); e.g. Qwen3.5/3.8-27B (5120) is not supported by the pinned engine`);
  }
  if (layers != null && (!Number.isInteger(layers) || layers < 1 || layers > 64)) {
    return fail(`Official qwen35 loader supports 1..64 layers (this GGUF declares ${layers})`);
  }
  if (heads != null && (!Number.isInteger(heads) || heads < 1 || heads > 64)) {
    return fail(`Official qwen35 loader supports 1..64 attention heads (this GGUF declares ${heads})`);
  }
  if (kv != null && (!Number.isInteger(kv) || kv < 1 || kv > 64)) {
    return fail(`Official qwen35 loader supports 1..64 KV heads (this GGUF declares ${kv})`);
  }
  if (heads != null && kv != null) {
    if (heads % kv !== 0) return fail(`Official qwen35 loader requires attention heads (${heads}) to be divisible by KV heads (${kv})`);
    const ratio = heads / kv;
    if ((ratio & (ratio - 1)) !== 0) return fail(`Official qwen35 loader requires the GQA ratio to be a power of two (got ${heads}/${kv})`);
  }
  if (headDim != null && headDim !== 128 && headDim !== 256) {
    return fail(`Official qwen35 loader requires head_dim 128 or 256 (this GGUF declares ${headDim})`);
  }
  if (meta.ropeDim != null) {
    if (!Number.isInteger(meta.ropeDim) || meta.ropeDim < 2 || meta.ropeDim > 256 || meta.ropeDim % 2 !== 0) {
      return fail(`Official qwen35 loader requires rope.dimension_count to be even in 2..256 (this GGUF declares ${meta.ropeDim})`);
    }
    if (headDim != null && meta.ropeDim > headDim) {
      return fail(`Official qwen35 loader requires rope.dimension_count (${meta.ropeDim}) <= head_dim (${headDim})`);
    }
  }
  const experts = meta.experts ?? 0;
  const used = meta.expertsUsed ?? 0;
  if (!Number.isInteger(experts) || experts < 0 || experts > 512) {
    return fail(`Official qwen35 loader supports 0..512 experts (this GGUF declares ${experts})`);
  }
  if (!Number.isInteger(used) || used < 0 || used > 16) {
    return fail(`Official qwen35 loader supports 0..16 active experts (this GGUF declares ${used})`);
  }
  if (experts === 0) {
    if (used !== 0) return fail('Official qwen35 loader requires expert_used_count 0 for a dense model');
    if (meta.feedForward != null && (!Number.isInteger(meta.feedForward) || meta.feedForward < 32 || meta.feedForward > 32768 || meta.feedForward % 32 !== 0)) {
      return fail(`Official qwen35 loader requires feed_forward_length to be a multiple of 32 in 32..32768 (this GGUF declares ${meta.feedForward})`);
    }
  } else {
    if (used === 0) return fail('Official qwen35 MoE loader requires at least one active expert');
    if (used > experts) return fail(`Official qwen35 loader requires expert_used_count (${used}) <= expert_count (${experts})`);
    if (dim != null && used * dim > 32768) {
      return fail(`Official qwen35 loader requires expert_used_count * embedding_length <= 32768 (got ${used} * ${dim})`);
    }
    if (meta.expertFeedForward != null) {
      const ff = meta.expertFeedForward;
      if (!Number.isInteger(ff) || ff < 32 || ff > 32768 || ff % 32 !== 0) {
        return fail(`Official qwen35 loader requires expert_feed_forward_length to be a multiple of 32 in 32..32768 (this GGUF declares ${ff})`);
      }
      if (used * ff > 32768) return fail(`Official qwen35 loader requires expert_used_count * expert_feed_forward_length <= 32768 (got ${used} * ${ff})`);
    }
    if (meta.expertSharedFeedForward != null) {
      const shared = meta.expertSharedFeedForward;
      if (!Number.isInteger(shared) || shared < 32 || shared > 32768 || shared % 32 !== 0) {
        return fail(`Official qwen35 loader requires expert_shared_feed_forward_length to be a multiple of 32 in 32..32768 (this GGUF declares ${shared})`);
      }
    }
  }
  if (meta.ssmStateSize != null && meta.ssmStateSize !== 128) {
    return fail(`Official qwen35 loader requires ssm.state_size 128 (this GGUF declares ${meta.ssmStateSize})`);
  }
  if (meta.ssmConvKernel != null && meta.ssmConvKernel !== 4) {
    return fail(`Official qwen35 loader requires ssm.conv_kernel 4 (this GGUF declares ${meta.ssmConvKernel})`);
  }
  if (meta.ssmGroupCount != null) {
    const groups = meta.ssmGroupCount;
    if (!Number.isInteger(groups) || groups < 1 || groups > 32 || (groups & (groups - 1)) !== 0) {
      return fail(`Official qwen35 loader requires ssm.group_count to be a power of two in 1..32 (this GGUF declares ${groups})`);
    }
  }
  if (meta.ssmTimeStepRank != null && (!Number.isInteger(meta.ssmTimeStepRank) || meta.ssmTimeStepRank < 1 || meta.ssmTimeStepRank > 64)) {
    return fail(`Official qwen35 loader requires ssm.time_step_rank in 1..64 (this GGUF declares ${meta.ssmTimeStepRank})`);
  }
  return { ok: true };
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
    const spec = archSpec(meta?.arch);
    const backend = spec?.backend;
    if (!meta?.ok || !backend || meta.adapter || meta.control) return { serves: false, reason: `Official llm.asm has no GPU backend for ${meta?.arch ?? 'this non-GGUF input'}` };
    if (!modelPath.toLowerCase().endsWith('.gguf')) return { serves: false, reason: 'Official GPU engines load GGUF weights directly' };
    if (Buffer.byteLength(modelPath, 'utf8') > 255) return { serves: false, reason: 'The official HTTP server limits its model ID (the GGUF path) to 255 UTF-8 bytes' };
    if (/-\d{5}-of-\d{5}\.gguf$/i.test(modelPath)) {
      // The official qwen35 backend reads Qwen4's main shard (00001-of-00002)
      // directly; its sibling 00002-of-00002 is the IQ4_NL PLE table passed
      // via --ple-gguf. Every other split model still needs a merged GGUF.
      const isQwen4Main = spec?.ple === true && /-00001-of-00002\.gguf$/i.test(modelPath);
      if (!isQwen4Main) return { serves: false, reason: 'Official llm.asm requires a single-file GGUF; merge the shards first' };
    }
    if (meta.fileType === 41 || /(?:Q1_0|Q2_0|PQ2_0)/i.test(path.basename(modelPath))) return { serves: false, reason: 'Ternary fork weights are not supported by the official SASS loaders' };
    const formats = backend === 'qwen35' ? [0, 1, 7, 14, 15, 16, 17, 18, 30, 32] : [0, 1, 7, 14, 15, 18];
    if (meta.fileType == null || !formats.includes(meta.fileType)) return { serves: false, reason: `Unsupported or undeclared GGUF quantization ${meta.fileType ?? 'unknown'} for the official ${backend} loader` };
    // The official loaders enforce a fixed attention head width: dense and
    // multi-arch require head_dim 128, while the qwen35 backend accepts 128 or
    // 256. Reject a mismatch before spawn instead of letting gpu_model_init
    // fail with an opaque err=4 (Llama 3.2 1B's head_dim is 64).
    const allowedHeadDims = backend === 'qwen35' ? [128, 256] : [128];
    if (meta.headDim != null && !allowedHeadDims.includes(meta.headDim)) {
      return {
        serves: false,
        reason: `This GGUF uses head_dim ${meta.headDim}; the official ${backend} loader requires head_dim ${allowedHeadDims.join(' or ')}. Llama 3.2 1B (head_dim 64) is not supported — choose a compatible model such as Qwen3, Qwen3.5, Llama 3.1 8B or Llama 3.2 3B.`,
      };
    }
    const geometry = officialGeometryVerdict(meta);
    if (!geometry.ok) return { serves: false, reason: geometry.reason };
    if (spec?.ple) {
      let p: Record<string, string> = {};
      try { p = profileOf(profile); } catch { /* invalid profiles are refused by the profile API */ }
      const plePath = qwen4PlePath(modelPath, p);
      const ple = verifyPleGguf(plePath);
      if (!ple.ok) {
        return {
          serves: false,
          family: true,
          needsSetup: true,
          reason: p.ple
            ? `Qwen4 PLE sidecar ${plePath} is not usable: ${ple.reason}. Point the PLE field at an IQ4_NL PLE table (Unsloth's ...-00002-of-00002.gguf or engram IQ4_NL file).`
            : `Qwen4 requires its matching IQ4_NL PLE sidecar at ${plePath} (${ple.reason}). Download the Unsloth UD-IQ4_XS pair (00001-of-00002 main shard + 00002-of-00002 PLE table) or set the PLE GGUF path in the model settings.`,
        };
      }
    }
    if (process.platform !== 'linux' || process.arch !== 'x64') {
      return { serves: false, family: true, reason: 'Official llm.asm SASS serving requires native Linux x86-64 (not supported on Windows/macOS); UEFI ISO builds can be booted separately.' };
    }
    if (!supported()) {
      return { serves: false, family: true, reason: 'WSL2 (/dev/dxg) is not supported: official llm.asm requires native Linux x86-64 with /dev/nvidia* NVRM devices. UEFI ISO builds can be booted separately.' };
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
      const ctx = Math.max(128, Math.min(host.defaultCtx(), input.meta?.maxCtx || 32768, ctxCapFor(input.meta?.arch)));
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
    pruneProfile: p => Object.keys(p).filter(key => !['gpu', 'kv', 'defaultTemperature', 'ple'].includes(key)),
    resolveCtx: ({ requested, meta }) => Math.max(128, Math.min(requested || host.defaultCtx(), meta?.maxCtx || 32768, ctxCapFor(meta?.arch))),
    // --model is BOTH the child's file path and the server's advertised ID.
    // An alias here would make the child open a nonexistent weights file.
    resolveModelId: async ({ modelPath }) => modelPath,
    profile: {
      intro: text('Default temperature is 0 (greedy); explicit request temperatures are preserved. GGUF includes the tokenizer. GPU ordinals follow PCI bus order. Qwen4 also reads its matching IQ4_NL PLE GGUF (auto-paired from the Unsloth shard pair when empty).', '默认温度为 0（贪心生成），请求显式设置的温度保持不变。GGUF 自带分词器。GPU 编号按 PCI 总线顺序排列。Qwen4 还需配套的 IQ4_NL PLE GGUF（留空时从 Unsloth 分片对自动配对）。'),
      groups: [{ id: 'gpu', label: text('Official SASS runtime', '官方 SASS 运行时'), fields: [
        { key: 'defaultTemperature', kind: 'number', defaultValue: 0, min: 0, max: 2, step: 0.1, label: text('Default temperature', '默认温度'), hint: text('Used when the request omits temperature; explicit values win. Restart to apply. Zero is greedy; nonzero sampling is slower in this runtime.', '请求未传温度时使用，显式请求值优先。重启模型后生效。0 为贪心生成；当前运行时非零温度较慢。') },
        { key: 'gpu', kind: 'text', label: text('GPU ordinal', 'GPU 编号'), placeholder: 'auto', hint: text('Empty selects the first accessible GPU in host PCI order, including cloud containers.', '留空按宿主机 PCI 顺序自动选择可访问的显卡，适用于云容器。') },
        { key: 'kv', kind: 'select', label: text('KV cache precision', 'KV 缓存精度'), hint: text('Empty keeps the upstream default; FP16 uses less VRAM. Tune measures both precisions on this model.', '留空使用上游默认值；FP16 节省显存。调优会在此模型上实测两种精度。'), options: [
          { value: 'fp16', label: 'FP16' }, { value: 'fp32', label: 'FP32' },
        ] },
        { key: 'ple', kind: 'text', label: text('Qwen4 PLE GGUF (optional)', 'Qwen4 PLE GGUF（可选）'), picker: 'file', pickerRole: 'ple', mono: true, hint: text('IQ4_NL PLE sidecar for Qwen4. Empty pairs the sibling 00002-of-00002 shard (or -PLE.gguf) next to the main GGUF.', 'Qwen4 的 IQ4_NL PLE 侧车文件。留空自动配对主 GGUF 旁的 00002-of-00002 分片（或 -PLE.gguf）。') },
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
      const missingTools = missingBuildTools();
      if (missingTools.length) return { ok: false, code: 'missing-build-tools', error: `Missing build tools: ${missingTools.join(', ')}. Install them first: ${installBuildToolsHint(missingTools)}` };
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
    spawnPlan: async (facts, services) => {
      const extraArgs = facts.options?.extraArgs ?? [];
      const reserved = extraArgs.find(arg => arg === '--engine-arg' || arg === '--engine-args');
      if (reserved) return { error: `extraArgs must list engine argument values only; ${reserved} is generated by the plugin` };
      const meta = host.readGgufMeta(facts.modelPath);
      const verdict = serves({ modelPath: facts.modelPath, profile: facts.profile, meta });
      if (!verdict.serves) return { error: verdict.reason || 'Model cannot run' };
      const spec = archSpec(meta?.arch);
      if (!spec) return { error: `Official llm.asm has no GPU backend for ${meta?.arch ?? 'this non-GGUF input'}` };
      const p = profileOf(facts.profile);
      const tools = spec.toolFormat;
      const upstreamPort = await services.allocatePort();
      const template = spec.template;
      const engineBinary = binary(spec.backend);
      const engineArgs = ['--serve-abi', '--gpu', gpuOrdinal(p.gpu), '--max-seq', String(facts.ctx)];
      if (p.kv) engineArgs.push(`--kv-${p.kv}`);
      if (spec.ple) engineArgs.push('--ple-gguf', qwen4PlePath(facts.modelPath, p));
      if (extraArgs.length) engineArgs.push(...extraArgs);
      if (engineArgs.length > 16) return { error: 'Official HTTP server accepts at most 16 engine argument values' };
      const defaultTemperature = Number(p.defaultTemperature ?? 0);
      const toolArgs = ['-B', toolServer, '--host', facts.host, '--port', String(facts.port), '--upstream-port', String(upstreamPort), '--tool-format', tools ?? 'none', '--model', facts.modelPath, '--default-temperature', String(defaultTemperature), '--'];
      // Pinned runtime/cli/main.asm rejects every GGUF whose `split.count` is
      // above 1 (`plan_error`) before it reaches a backend. Qwen4's official
      // UD-IQ4_XS delivery is exactly such a pair: the complete main shard
      // (…-00001-of-00002.gguf) plus the PLE N-gram shard (…-00002-of-00002.gguf)
      // passed via `--ple-gguf`. Launching the official asm-llm-server directly
      // skips only that facade check; the server still spawns the pinned qwen35
      // backend, which reads both GGUFs itself (`gg_parse_ple_mem`).
      // The adapter expands this readable group into the repeated
      // `--engine-arg` pairs the official server CLI requires.
      const engineFlags = engineArgs.length ? ['--engine-args', ...engineArgs] : [];
      if (spec.direct) {
        const serverArgs = ['--engine', engineBinary, '--model', facts.modelPath, '--template', template, '--host', facts.host, '--port', String(upstreamPort), ...engineFlags];
        return [{ key: facts.runId, requestDefaults: { temperature: defaultTemperature }, cmd: 'python3', args: [...toolArgs, binary('asm-llm-server'), ...serverArgs], cwd: binDir(), aux: false, port: facts.port }];
      }
      const args = ['serve', facts.modelPath, '--', '--host', facts.host, '--port', String(upstreamPort),
        '--engine', engineBinary, '--template', template, ...engineFlags];
      return [{ key: facts.runId, requestDefaults: { temperature: defaultTemperature }, cmd: 'python3', args: [...toolArgs, binary('llm-asm'), ...args], cwd: binDir(), aux: false, port: facts.port }];
    },
  };
  const engine: EngineDef = {
    id: ENGINE_ID, name: 'llm.asm', repo: REPOSITORY,
    legacyHomeDirectory: ENGINE_ID,
    description: 'Official alesha-pro/llm.asm: static Linux SASS inference, direct GGUF loading; UEFI ISO builder included',
    binaryNames: ['llm-asm', 'llm-asm-http.py', 'asm-llm-gpu', 'asm-llm-server', 'qwen35', 'multi-arch'],
    // Source-built engine: there is no release archive to install. Declaring a
    // release target here makes the console render the engine-level release
    // installer (which can only answer `asset-missing`). The runtime is
    // installed through the declared `runtime` asset below; `launchTargets`
    // advertises the native SASS target once that runtime exists on disk.
    targets: () => [],
    matchAssets: () => null,
    resolveRelease: async () => ({ kind: 'source', tag: REVISION, assets: [] }),
    recommendTarget: d => d.arch === 'x64' && d.nvidia && supported() ? TARGET : null,
    runtime,
  };
  return { engine, environment: async () => {
    const installed = ready();
    const reports: Array<{ code: string; status: 'present' | 'missing' | 'unsupported' | 'unknown'; params?: Record<string, string> }> = [
      { code: 'platform', status: supported() ? 'present' as const : 'unsupported' as const },
      { code: 'runtime', status: installed ? 'present' as const : 'missing' as const },
      { code: 'nvrm', status: supported() ? fs.existsSync('/dev/nvidiactl') ? 'present' as const : 'missing' as const : 'unknown' as const },
    ];
    // Source-build prerequisites only matter while the runtime is not built yet.
    if (process.platform === 'linux' && !installed) {
      const missing = missingBuildTools();
      reports.push(missing.length
        ? { code: 'toolchain', status: 'missing' as const, params: { tools: missing.join(', '), install: installBuildToolsHint(missing) } }
        : { code: 'toolchain', status: 'present' as const });
    }
    return reports;
  } };
}
