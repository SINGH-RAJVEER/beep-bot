# BeepBot compiler

The compiler is the Python application for training, evaluation, CLI
inference, and the optional FastAPI server.

## Layout

```text
compiler/
  src/slm/       importable model, post-processing, and API package
  scripts/       training, evaluation, and ONNX export commands
  configs/       versioned training configuration
  data/          prepared datasets and euphemism dictionary
  tests/         pytest suite
  main.py        compatibility entry point
```

The importable package uses the `src` layout so tests and deployments exercise
the installed package rather than accidentally importing from the repository
root. Start the API from the repository root with `bun run compiler:dev`.
