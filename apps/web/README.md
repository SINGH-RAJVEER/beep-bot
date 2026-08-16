# Beep Bot Web

The web client is a React application bundled with `Bun.build`, styled with Tailwind CSS, and served by `Bun.serve`.

```bash
	bun run dev       # Build assets and serve on port 3000
	bun run build     # Typecheck, bundle JavaScript, and build CSS
	bun run lint      # Run Biome checks
	bun run format    # Format source files with tabs
	bun run serve     # Serve the existing dist/ directory
```

The Bun server serves `dist/` as static files. Browser inference runs locally
with the exported ONNX bundles and does not proxy requests to a backend.

The ignored ONNX bundles can be downloaded from
[RajveeerSingh/beepbot](https://huggingface.co/RajveeerSingh/beepbot). See the
repository setup guide for the download commands.
