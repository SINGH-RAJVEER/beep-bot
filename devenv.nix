{ pkgs, ... }:
{
	packages = [
		pkgs.bun
		pkgs.git-lfs
		pkgs.uv
	];

	env = {
		ADAPTER_PATH = "./output/bart-detox-childfriendly/final_adapter";
		BASE_MODEL = "./output/bart-base";
		DICT_PATH = "./apps/compiler/data/euphemism_dict.json";
	};

	processes = {
		web.exec = "bun run dev";
	};

	scripts = {
		build.exec = "bun run build";
		install.exec = "git lfs install --local && bun install && cd apps/compiler && uv sync --extra dev";
		test.exec = "bun run test";
	};
}
