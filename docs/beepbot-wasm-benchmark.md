# BeepBot single-core WASM throughput

**19.92 output tokens/s** on one logical CPU of an Intel Xeon Platinum 8573C cloud VM. This was **ONNX Runtime Web's WASM backend in Node.js**, not a browser-tab benchmark, a native ONNX Runtime benchmark, or a GPU test.

| Measurement | Result |
| --- | ---: |
| Timed requests | 15 (5 inputs × 3 repetitions, batch size 1) |
| Generated output tokens | 156 |
| Total time in generation | 7.832 s |
| Median generation latency | 511 ms |
| 95th-percentile generation latency | 764 ms |

The run was pinned to logical CPU 0 with `taskset`; WASM used one thread. Version: Node v24.24.0, Transformers.js 3.8.0, ONNX Runtime Web 1.22.0. The five fixture prompts were run once before timing. The timed region includes the encoder and beam-search generation (`num_beams=4`, up to 128 new tokens, no-repeat 3-grams). It excludes file loading, tokenization, decoding to text and regex post-processing. Throughput uses the chosen output tokens, excluding BART's beginning, end and padding tokens; it does not count work across all beams.

## Model and reproduction

The FP32 bundle was re-exported from [BeepBot's published adapter](https://huggingface.co/RajveeerSingh/beepbot/tree/06734467b03cf898b9afff54fa566c1dc1d8b3be/adapter) and [BART-base](https://huggingface.co/facebook/bart-base/tree/aadd2ab0ae0c8268c7c9693540e9904811f36177). It used the repository's ONNX export settings and Optimum's merged decoder. This is not a claim that the bundle is byte-identical to an existing deployed asset.

- Encoder SHA-256: `ffad1d670d7dc2b9d6fa4f354c41faf2b48d537bd1b3e80b1be5205061030a2a`
- Merged decoder SHA-256: `ad125d971405404f57509c6754a4d473bac870db8fd76ef5f18ccf486bab4b3d`

With the FP32 bundle and the versions above installed under `apps/web`:

```sh
taskset -c 0 node scripts/benchmark-wasm.mjs /path/to/beepbot-wasm cpu-wasm-result.json
```

Use an allowed logical CPU if CPU 0 is unavailable. See the [aggregate result and individual timings](evaluation/wasm-single-core-2026-12-14.json). The five short prompts are a small fixed workload, not a device- or workload-wide latency guarantee.
