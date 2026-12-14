#!/usr/bin/env node
// Run under Node.js with CPU affinity restricted to one logical CPU.
// Usage: node scripts/benchmark-wasm.mjs <FP32 bundle directory> <output.json>
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { cpus } from 'node:os';
import { resolve, sep } from 'node:path';
import * as wasm from 'onnxruntime-web/wasm';

const [directory, output] = process.argv.slice(2);
assert(directory && output, 'Pass the exported FP32 bundle directory and result file');
const root = resolve(directory);
const meta = JSON.parse(await readFile(resolve(root, 'beepbot.json'), 'utf8'));
assert.equal(meta.precision, 'fp32');
assert.equal(meta.execution_provider, 'wasm');

// Use the WebAssembly runtime explicitly, even though this is a Node benchmark.
wasm.env.wasm.numThreads = 1;
wasm.env.wasm.proxy = false;
const wasmDir = new URL('./node_modules/onnxruntime-web/dist/', import.meta.url);
wasm.env.wasm.wasmPaths = {
  mjs: new URL('ort-wasm-simd-threaded.mjs', wasmDir).href,
  wasm: new URL('ort-wasm-simd-threaded.wasm', wasmDir).href,
};
wasm.env.wasm.wasmBinary = new Uint8Array(await readFile(new URL(wasm.env.wasm.wasmPaths.wasm)));
globalThis[Symbol.for('onnxruntime')] = wasm;
const { AutoModelForSeq2SeqLM, AutoTokenizer, env, Tensor } =
  await import('@huggingface/transformers');
env.allowLocalModels = true;
env.allowRemoteModels = false;
env.useFS = true;
env.useFSCache = false;
env.localModelPath = root + sep;
assert.equal(env.backends.onnx.wasm.numThreads, 1);

const inputs = [
  'This is a damn mess.',
  'That was a stupid thing to say in the meeting.',
  'I cannot believe how damn hard it was to find the right bus.',
  'Shut up for a second and let me finish explaining what happened.',
  'I was so damn happy that our team finally fixed the stupid bug before the demo.',
];
const modelId = root;
const startLoad = performance.now();
const tokenizer = await AutoTokenizer.from_pretrained(modelId, { local_files_only: true });
const model = await AutoModelForSeq2SeqLM.from_pretrained(modelId, {
  device: 'auto', session_options: { executionProviders: ['wasm'] }, dtype: 'fp32', local_files_only: true,
});
const localModelLoadMs = performance.now() - startLoad;
const batches = await Promise.all(inputs.map(text => tokenizer(text, { truncation: true, max_length: 128 })));
const settings = { max_new_tokens: 128, num_beams: 4, no_repeat_ngram_size: 3 };
async function generate(input) {
  const start = performance.now();
  const result = await model.generate({ ...input, ...settings });
  const elapsedMs = performance.now() - start;
  const ids = (result instanceof Tensor ? result : result.sequences).data;
  const tokens = Array.from(ids, Number).filter(id => id !== 0 && id !== 1 && id !== 2).length;
  assert(tokens > 0 && elapsedMs > 0, 'Expected generated content tokens and measurable latency');
  return { elapsedMs, tokens };
}
for (const input of batches) await generate(input); // first pass is not timed
const trials = [];
for (let rep = 0; rep < 3; rep++) {
  for (const [index, input] of batches.entries()) {
    trials.push({ input_index: index, ...await generate(input) });
  }
}
const seconds = trials.reduce((t, x) => t + x.elapsedMs, 0) / 1000;
const tokens = trials.reduce((t, x) => t + x.tokens, 0);
const latencies = trials.map(x => x.elapsedMs).sort((a, b) => a - b);
const proc = await readFile('/proc/self/status', 'utf8').catch(() => '');
const affinity = proc.match(/^Cpus_allowed_list:\s*(.+)$/m)?.[1] ?? null;
const result = {
  platform: process.platform, node: process.version, cpu: cpus()[0]?.model ?? null,
  affinity, backend: 'onnxruntime-web WASM (Node.js)', threads: wasm.env.wasm.numThreads,
  precision: 'fp32', settings, warmup_requests: batches.length, timed_requests: trials.length,
  timed_region: 'model.generate only, including encoder and decoder; no tokenization, download, or regex',
  token_count_definition: 'output sequence IDs excluding BART BOS, EOS and PAD; counts chosen output only',
  localModelLoadMs, tokens, seconds, tokens_per_second: tokens / seconds,
  p50_latency_ms: latencies[Math.floor(latencies.length / 2)],
  p95_latency_ms: latencies[Math.ceil(latencies.length * 0.95) - 1],
  trials,
};
await writeFile(output, JSON.stringify(result, null, 2) + '\n');
console.log(JSON.stringify(result, null, 2));
await model.dispose();

