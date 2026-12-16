import { expect, test } from 'bun:test';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createPlugin, ENGINE_ID, REPOSITORY, REVISION } from '../index.js';
import { registerEngine, unregisterEngine } from '../../../backend/src/local/engines.js';
import type { EngineHostSdk } from '../../../backend/src/local/engine-runtime.js';

test('registration migrates the existing official runtime and preserves old fork artifacts', async () => {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), 'ocr-asm-storage-'));
  const previous = process.env.OCR_HOME;
  const legacy = path.join(home, ENGINE_ID);
  const official = path.join(legacy, 'official');
  const bin = path.join(official, 'source', '00-engine', 'bin');
  fs.mkdirSync(bin, { recursive: true });
  for (const name of ['llm-asm', 'asm-llm-server', 'asm-llm-gpu', 'multi-arch', 'qwen35']) {
    fs.writeFileSync(path.join(bin, name), 'ELF fixture', { mode: 0o755 });
  }
  fs.writeFileSync(path.join(official, 'runtime.json'), JSON.stringify({ repository: REPOSITORY, revision: REVISION }));
  fs.mkdirSync(path.join(legacy, 'prepared'));
  fs.writeFileSync(path.join(legacy, 'prepared', 'model.asmbin'), 'old fork weights');
  const destination = path.join(home, 'engines', ENGINE_ID);
  fs.mkdirSync(path.join(destination, 'v1-cpu'), { recursive: true });
  fs.writeFileSync(path.join(destination, 'v1-cpu', 'existing'), 'existing build');
  const host = {
    ocrHome: () => home,
    engineInstallRoot: () => path.join(home, 'engines'),
  } as EngineHostSdk;
  const plugin = createPlugin(host);
  try {
    process.env.OCR_HOME = home;
    expect(plugin.engine.legacyHomeDirectory).toBe(ENGINE_ID);
    registerEngine(plugin.engine);
    expect(fs.existsSync(legacy)).toBe(false);
    expect((await plugin.environment()).find(row => row.code === 'runtime')?.status).toBe('present');
    expect(plugin.engine.runtime!.assets!().find(row => row.id === 'runtime')?.name).toBe(path.join(destination, 'official'));
    expect(fs.readFileSync(path.join(destination, 'prepared', 'model.asmbin'), 'utf8')).toBe('old fork weights');
    expect(fs.readFileSync(path.join(destination, 'v1-cpu', 'existing'), 'utf8')).toBe('existing build');
    registerEngine(plugin.engine);
    expect(fs.existsSync(legacy)).toBe(false);
  } finally {
    unregisterEngine(ENGINE_ID);
    if (previous === undefined) delete process.env.OCR_HOME;
    else process.env.OCR_HOME = previous;
    fs.rmSync(home, { recursive: true, force: true });
  }
});
