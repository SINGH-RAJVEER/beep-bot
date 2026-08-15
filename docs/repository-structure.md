# Repository structure

BeepBot is a polyglot monorepo. It uses the common `apps/` convention for
deployable applications and keeps Python package code in a `src/` layout, as
recommended by the Python Packaging User Guide.

```text
apps/
  web/                         React application with WebGPU and WASM inference
  compiler/                    Python training and inference application
    src/slm/                   installable Python package
    scripts/                   workflow commands
    configs/                   training configuration
    data/                      datasets and safety dictionary
    tests/                     compiler tests
output/                        generated model artifacts
docs/                          architecture and operational documentation
```

There is no shared browser/server inference package: the browser consumes ONNX
artifacts, while the compiler uses PyTorch and Transformers. Keeping these
execution paths in separate applications prevents accidental runtime coupling.

The API module is `apps/compiler/src/slm/api.py`. `main.py` remains as a small
compatibility shim for existing commands, but new commands should target
`slm.api:app` after `uv sync`.

References:

- [Nx monorepo concepts](https://nx.dev/docs/concepts/decisions/why-monorepos)
- [Python Packaging User Guide: src layout](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/)
