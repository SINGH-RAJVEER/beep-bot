import { extname, join, resolve } from "node:path";

const port = Number(process.env.PORT ?? 3000);
const host = process.env.HOST ?? "0.0.0.0";
const apiUrl = process.env.API_URL ?? "http://localhost:8000";
const dist = resolve("./dist");

const contentTypes = {
	".css": "text/css; charset=utf-8",
	".html": "text/html; charset=utf-8",
	".js": "text/javascript; charset=utf-8",
	".json": "application/json; charset=utf-8",
	".svg": "image/svg+xml",
};

async function proxy(request, pathname, search) {
	const target = new URL(`${pathname}${search}`, apiUrl);
	const headers = new Headers(request.headers);
	headers.delete("host");
	const body = ["GET", "HEAD"].includes(request.method) ? undefined : await request.arrayBuffer();

	try {
		return await fetch(target, {
			method: request.method,
			headers,
			body,
		});
	} catch (error) {
		console.error(`Unable to reach compiler at ${target}:`, error);
		return Response.json({ detail: "Compiler service unavailable" }, { status: 502 });
	}
}

async function serveStatic(pathname) {
	const requested = pathname === "/" ? "index.html" : pathname.slice(1);
	const filePath = resolve(join(dist, requested));
	if (!filePath.startsWith(`${dist}/`)) {
		return new Response("Not found", { status: 404 });
	}

	const file = Bun.file(filePath);
	if (await file.exists()) {
		const type = contentTypes[extname(filePath)];
		return new Response(file, type ? { headers: { "Content-Type": type } } : undefined);
	}

	if (!extname(pathname)) {
		return new Response(Bun.file(join(dist, "index.html")), {
			headers: { "Content-Type": contentTypes[".html"] },
		});
	}

	return new Response("Not found", { status: 404 });
}

const server = Bun.serve({
	hostname: host,
	port,
	async fetch(request) {
		const url = new URL(request.url);
		if (url.pathname.startsWith("/api/") || url.pathname === "/health") {
			return proxy(request, url.pathname, url.search);
		}
		return serveStatic(url.pathname);
	},
});

console.log(`Beep Bot web server listening on ${server.url}`);
