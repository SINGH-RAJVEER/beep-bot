# BeepBot compiler

The compiler is the Python application for training, evaluation, CLI inference,
and browser ONNX export.

## Layout

```text
compiler/
  src/slm/       importable model, inference, and post-processing package
  scripts/       training, evaluation, and ONNX export commands
  configs/       versioned training configuration
  data/          prepared datasets and euphemism dictionary
  tests/         pytest suite
```

The importable package uses the `src` layout so tests and deployments exercise
the installed package rather than accidentally importing from the repository
root. Nx exposes the compiler's test, training, evaluation, and ONNX export
targets from the repository root.
