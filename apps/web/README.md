# Beep Bot Web

The web client is a React application bundled with `Bun.build`, styled with Tailwind CSS, and served by `Bun.serve`.

```bash
	bun run dev       # Build assets and serve on port 3000
	bun run build     # Typecheck, bundle JavaScript, and build CSS
	bun run lint      # Run Biome checks
	bun run format    # Format source files with tabs
	bun run serve     # Serve the existing dist/ directory
```

The Bun server serves `dist/` and proxies `/api/*` and `/health` to `API_URL`, which defaults to `http://localhost:8000`.
