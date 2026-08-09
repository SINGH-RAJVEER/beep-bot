import { cp, mkdir, rm } from "node:fs/promises";
import { basename } from "node:path";

const dist = "./dist";

await rm(dist, { recursive: true, force: true });
await mkdir(`${dist}/assets`, { recursive: true });

const result = await Bun.build({
	entrypoints: ["./src/main.tsx"],
	outdir: `${dist}/assets`,
	target: "browser",
	minify: true,
	define: {
		"process.env.NODE_ENV": JSON.stringify("production"),
	},
});

if (!result.success) {
	console.error("Bun failed to bundle the web application.");
	for (const log of result.logs) console.error(log);
	process.exit(1);
}

const javascript = result.outputs.find((output) => output.path.endsWith(".js"));
if (!javascript) {
	throw new Error("Bun did not produce a JavaScript bundle.");
}

await cp("./public", dist, { recursive: true });
await Bun.write(
	`${dist}/index.html`,
	`<!doctype html>
<html lang="en">
	<head>
		<meta charset="UTF-8" />
		<link rel="icon" type="image/svg+xml" href="/favicon.svg" />
		<meta name="viewport" content="width=device-width, initial-scale=1.0" />
		<title>Beep Bot</title>
		<link rel="preconnect" href="https://fonts.googleapis.com" />
		<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
		<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap" rel="stylesheet" />
		<link rel="stylesheet" href="/styles.css" />
	</head>
	<body>
		<div id="root"></div>
		<script type="module" src="/assets/${basename(javascript.path)}"></script>
	</body>
</html>
`,
);
