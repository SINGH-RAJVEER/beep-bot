default:
	@just --list

install:
	git lfs install --local
	git lfs pull
	bun install
	cd apps/compiler && uv sync --extra dev

dev:
	devenv up

web:
	bun run dev

compiler:
	bun run compiler:dev

export-onnx:
	bun run export:onnx

build:
	bun run build

lint:
	bun run lint

format:
	bun run format

format-check:
	bun run format:check

test:
	bun run test

check: format-check lint build test

graph:
	bun run graph
