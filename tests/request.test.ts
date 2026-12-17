import { describe, expect, test } from 'bun:test';
import { validateRequest } from '../request.js';
import type { CanonicalRequest } from '../../../backend/src/ir/types.js';

const base: CanonicalRequest = { model: 'local/qwen', stream: false, input: [{ type: 'message', role: 'user', content: [{ type: 'text', text: 'hi' }] }] };
describe('official native HTTP semantics', () => {
  test('function tools and history require the verified Qwen3 adapter', () => {
    const request: CanonicalRequest = { ...base, tools: [{ type: 'function', function: { name: 'f', parameters: { type: 'object' } } }], toolChoice: { type: 'auto' }, parallelToolCalls: false };
    expect(validateRequest(request, true)).toBeNull();
    expect(validateRequest(request)).not.toBeNull();
    expect(validateRequest({ ...base, tools: [{ type: 'function', function: { name: 'f', strict: true } }] }, true)).not.toBeNull();
    expect(validateRequest({ ...base, input: [{ type: 'tool_result', callId: 'c1', content: [{ type: 'text', text: '42' }] }] }, true)).toBeNull();
  });
  test('text prompts, multiple system messages and supported generation parameters survive unchanged', () => {
    const request: CanonicalRequest = { ...base, instructions: 'first system', input: [
      { type: 'message', role: 'system', content: [{ type: 'text', text: 'second system' }] },
      ...base.input,
    ], generation: { temperature: 0, maxOutputTokens: 2048, stop: ['END'] }, streamOptions: { includeUsage: true } };
    const before = JSON.stringify(request);
    expect(validateRequest(request)).toBeNull();
    expect(JSON.stringify(request)).toBe(before);
  });
  test.each(['topP', 'topK', 'seed', 'presencePenalty', 'frequencyPenalty'])('refuses sampling parameter %s before the native server can ignore it', (key) => {
    expect(validateRequest({ ...base, generation: { [key]: 1 } })?.parameter).toBe(`generation.${key}`);
  });
  test('refuses tools, replay items and unsupported format while tolerating request-level cache hints', () => {
    expect(validateRequest({ ...base, tools: [{ type: 'function', function: { name: 'f', description: 'test', parameters: {} } }] })?.parameter).toBe('tools');
    expect(validateRequest({ ...base, input: [{ type: 'tool_result', callId: 'c', content: [] }] })?.parameter).toBe('input.tool_result');
    expect(validateRequest({ ...base, input: [{ type: 'reasoning', text: 'previous reasoning' }] })?.parameter).toBe('input.reasoning');
    expect(validateRequest({ ...base, cache: { key: 'prefix', retention: '24h' } })).toBeNull();
    expect(validateRequest({ ...base, input: [{ type: 'message', role: 'user', cache: { type: 'ephemeral' }, content: [{ type: 'text', text: 'hi' }] }] })?.parameter).toBe('input.message metadata');
    expect(validateRequest({ ...base, text: { format: { type: 'json_object' } } })?.parameter).toBe('text');
  });
  test('rejects a developer prompt or image rather than dropping it', () => {
    expect(validateRequest({ ...base, input: [{ type: 'message', role: 'developer', content: [{ type: 'text', text: 'must survive' }] }] })?.parameter).toBe('input.developer');
    expect(validateRequest({ ...base, input: [{ type: 'message', role: 'user', content: [{ type: 'image', source: { kind: 'url', url: 'https://example.com/image.png' } }] }] })?.parameter).toBe('input.content.image');
  });
  test('checks native generation limits and UTF-8 stop byte counts', () => {
    expect(validateRequest({ ...base, generation: { maxOutputTokens: 2049 } })).not.toBeNull();
    expect(validateRequest({ ...base, generation: { temperature: 3 } })).not.toBeNull();
    expect(validateRequest({ ...base, generation: { stop: ['中'.repeat(86)] } })).not.toBeNull();
  });
});
