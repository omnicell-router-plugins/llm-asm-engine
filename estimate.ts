import fs from 'node:fs';
import type { EngineHostSdk, EngineRuntime } from '../../backend/src/local/engine-runtime.js';

export function memoryEstimator(host: EngineHostSdk, executable: () => string): NonNullable<EngineRuntime['estimateResources']> {
  const cache = new Map<string, Promise<{ vramBytes: number; detail: Record<string, string> } | null>>();
  return async ({ modelPath, meta, profile, ctx }) => {
    // Both pinned Qwen backends initialize their serve ABI to FP16 KV.
    const kv = (profile as Record<string, unknown> | undefined)?.kv || 'fp16';
    const layout = meta?.arch === 'qwen3' ? 'phase07-native'
      : ['qwen35', 'qwen35moe'].includes(meta?.arch ?? '') ? 'phase08-padded-gguf' : null;
    // A packed-tensor estimate cannot describe a backend that repacks weights.
    // PLE sidecars have a separate residency policy; never omit their cost.
    if (!layout || (profile as Record<string, unknown> | undefined)?.ple || !['fp16', 'fp32'].includes(String(kv))) return null;
    const stat = fs.statSync(modelPath);
    const key = `${modelPath}|${stat.size}|${stat.mtimeMs}|${layout}|${ctx}|${kv}`;
    const existing = cache.get(key);
    if (existing) return existing;
    const pending = new Promise<{ vramBytes: number; detail: Record<string, string> } | null>(resolve => {
      const child = host.spawnChild(executable(), ['vram-plan', modelPath, '--context', String(ctx), '--cards', '24'], { stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
      const fields = new Map<string, string>();
      let settled = false;
      const finish = (result: { vramBytes: number; detail: Record<string, string> } | null) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        if (!result) cache.delete(key);
        resolve(result);
      };
      const timer = setTimeout(() => { host.killChild(child); finish(null); }, 4000);
      host.pipeChildLines(child.stdout, line => { const i = line.indexOf('='); if (i > 0) fields.set(line.slice(0, i), line.slice(i + 1)); });
      host.pipeChildLines(child.stderr, () => {});
      child.on?.('error', () => finish(null));
      child.on?.('exit', (code: number | null) => {
        const bytes = Number(fields.get(`required_${kv}_bytes`));
        finish(code === 0 && fields.get('weight_layout') === layout && Number.isSafeInteger(bytes) && bytes > 0 ? {
          vramBytes: bytes,
          detail: { 'en-US': 'Official weight + KV + recurrent-state budget; excludes runtime scratch space and driver overhead.', 'zh-CN': '官方权重＋KV＋循环状态预算；不含运行时临时缓冲和驱动开销。' },
        } : null);
      });
    });
    if (cache.size >= 32) cache.clear();
    cache.set(key, pending);
    return pending.catch(() => { cache.delete(key); return null; });
  };
}
