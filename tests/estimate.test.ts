import { test, expect } from 'bun:test';
import { EventEmitter } from 'node:events';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { memoryEstimator } from '../estimate.js';
import type { EngineHostSdk } from '../../../backend/src/local/engine-runtime.js';

test('native memory budget is parsed, cached by context/precision and failures retry', async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'ocr-estimate-'));
  const modelPath = path.join(root, 'm.gguf'); fs.writeFileSync(modelPath, 'fixture');
  let calls = 0, fail = false, layout = 'phase07-native';
  const host = {
    spawnChild: () => { calls++; const child = new EventEmitter() as any; child.stdout = {}; child.stderr = {}; queueMicrotask(() => child.emit('exit', fail ? 1 : 0)); return child; },
    pipeChildLines: (_: unknown, line: (s: string) => void) => { line('weight_layout='+layout); line('required_fp16_bytes=1103257600'); line('required_fp32_bytes=1573019648'); },
    killChild: () => {},
  } as unknown as EngineHostSdk;
  const estimate = memoryEstimator(host, () => '/native/llm-asm');
  const input = { modelPath, meta: { ok: true, arch: 'qwen3' }, profile: { kv: 'fp16' }, ctx: 4096 };
  try {
    expect((await estimate(input))?.vramBytes).toBe(1103257600);
    expect((await estimate(input))?.vramBytes).toBe(1103257600); expect(calls).toBe(1);
    expect((await estimate({ ...input, profile: { kv: 'fp32' } }))?.vramBytes).toBe(1573019648);
    // A different backend must not reuse a cached dense-layout answer.
    expect(await estimate({ ...input, meta: { ok: true, arch: 'qwen35' } })).toBeNull();
    layout = 'phase08-padded-gguf';
    for (const arch of ['qwen35', 'qwen35moe']) {
      expect((await estimate({ ...input, meta: { ok: true, arch } }))?.vramBytes).toBe(1103257600);
    }
    expect(await estimate({ ...input, meta: { ok: true, arch: 'qwen35moe' }, profile: { ple: '/sidecar.gguf' } })).toBeNull();
    expect(await estimate({ ...input, meta: { ok: true, arch: 'qwen4exp' } })).toBeNull();
    layout = 'phase07-native';
    fail = true; expect(await estimate({ ...input, ctx: 8192 })).toBeNull();
    fail = false; expect(await estimate({ ...input, ctx: 8192 })).not.toBeNull();
  } finally { fs.rmSync(root, { recursive: true, force: true }); }
});
