{ pkgs, config, ... }:
{
	packages = [
		pkgs.bun
		pkgs.git-lfs
		pkgs.uv
	];

	env = {
		ADAPTER_PATH = "${config.git.root}/output/bart-detox-childfriendly/final_adapter";
		BASE_MODEL = "${config.git.root}/output/bart-base";
		DICT_PATH = "${config.git.root}/apps/compiler/data/euphemism_dict.json";
	};

	processes = {
		compiler = {
			exec = "bun run compiler:dev";
			ready.http.get = {
				port = 8000;
				path = "/health";
			};
		};
		web = {
			exec = "bun run dev";
			ready.http.get = {
				port = 3000;
				path = "/";
			};
		};
	};

	scripts = {
		build.exec = "bun run build";
		install.exec = "git lfs install --local && bun install && cd apps/compiler && uv sync --extra dev";
		test.exec = "bun run test";
	};
}
