{ pkgs, ... }:

let
	root = toString ./.;
in
{
	packages = [
		pkgs.bun
		pkgs.uv
	];

	env = {
		API_URL = "http://127.0.0.1:8000";
		ADAPTER_PATH = "${root}/output/bart-detox-childfriendly/final_adapter";
		BASE_MODEL = "${root}/output/bart-base";
		DICT_PATH = "${root}/apps/compiler/data/euphemism_dict.json";
	};

	processes = {
		compiler.exec = "bun run compiler:dev";
		web.exec = "bun run dev";
	};

	scripts = {
		build.exec = "bun run build";
		install.exec = "bun install && cd apps/compiler && uv sync --extra dev";
		test.exec = "bun run test";
	};
}
