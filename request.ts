import type { CanonicalRequest } from '../../backend/src/ir/types.js';

/** Official HTTP server ignores unknown fields. Reject rather than silently
 * losing a tool, prompt part, cache instruction or sampling parameter. */
export function validateRequest(request: CanonicalRequest, functionTools = false): { parameter: string; reason: string } | null {
  const refuse = (parameter: string) => ({ parameter, reason: `Official llm.asm HTTP does not support '${parameter}'; the request was refused before any prompt or parameter could be discarded.` });
  // Request-level prompt-cache routing hints (prompt_cache_key/retention) ride
  // the gateway IR as `cache`; the native server has no field for them and
  // ignores them, so they are admitted here. Cache breakpoints attached to
  // tools, items or content parts remain refused below.
  const allowed = new Set(['model', 'stream', 'routerOptions', 'instructions', 'input', 'generation', 'streamOptions', 'cache']);
  if (functionTools) for (const key of ['tools', 'toolChoice', 'parallelToolCalls']) allowed.add(key);
  for (const [key, value] of Object.entries(request)) {
    if (value == null || allowed.has(key)) continue;
    if (key === 'tools' && Array.isArray(value) && value.length === 0) continue;
    if (key === 'text' && Object.keys(value).every(k => k === 'format') && request.text?.format?.type === 'text') continue;
    return refuse(key);
  }
  for (const [key, value] of Object.entries(request.generation ?? {})) {
    if (value == null) continue;
    if (!['maxOutputTokens', 'temperature', 'stop'].includes(key)) return refuse(`generation.${key}`);
  }
  const generation = request.generation;
  if (generation?.maxOutputTokens != null && (!Number.isInteger(generation.maxOutputTokens) || generation.maxOutputTokens < 1 || generation.maxOutputTokens > 2048)) return refuse('generation.maxOutputTokens (range 1–2048)');
  if (generation?.temperature != null && (!Number.isFinite(generation.temperature) || generation.temperature < 0 || generation.temperature > 2)) return refuse('generation.temperature (range 0–2)');
  if (generation?.stop && (generation.stop.length > 4 || generation.stop.some(s => Buffer.byteLength(s, 'utf8') < 1 || Buffer.byteLength(s, 'utf8') > 256))) return refuse('generation.stop (up to four strings, 1–256 UTF-8 bytes each)');
  for (const key of Object.keys(request.streamOptions ?? {})) if (key !== 'includeUsage') return refuse(`streamOptions.${key}`);
  if (functionTools) {
    for (const tool of request.tools ?? []) {
      if (tool.type !== 'function') return refuse(`tools.${tool.type}`);
      if (tool.function.strict === true) return refuse('tools.strict (constrained decoding)');
      if (tool.function.cache || tool.vendor) return refuse('tools metadata');
    }
    if (request.toolChoice && !['auto', 'none', 'required', 'function'].includes(request.toolChoice.type)) return refuse('toolChoice');
    if (request.toolChoice && ['required', 'function'].includes(request.toolChoice.type) && !request.tools?.length) return refuse('toolChoice without tools');
  }
  for (const item of request.input) {
    if (functionTools && item.type === 'tool_call') {
      if (item.signature || item.cache || item.vendor) return refuse('input.tool_call metadata');
      continue;
    }
    // Reasoning replay is template-dependent upstream. A text-only contract
    // makes no promise to replay it, including summaries and opaque items.
    if (item.type !== 'message' && !(functionTools && item.type === 'tool_result')) return refuse(`input.${item.type}`);
    if (item.type === 'message' && item.role === 'developer') return refuse('input.developer');
    if ((item.type === 'message' && item.name) || item.cache || (item.vendor && Object.keys(item.vendor).length)) return refuse('input.message metadata');
    for (const part of item.content) {
      if (part.type !== 'text') return refuse(`input.content.${part.type}`);
      if (part.signature || part.cache || part.annotations?.length || part.logprobs?.length) return refuse('input.content metadata');
    }
  }
  return null;
}
