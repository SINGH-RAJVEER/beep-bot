"""Export the merged BART adapter for browser inference with ONNX Runtime Web."""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from slm.model import load_for_inference


def export_bundle(
	merged_path: Path,
	tokenizer,
	dictionary_path: Path,
	output_path: Path,
	precision: str,
) -> None:
	"""Write one precision-specific ONNX Runtime Web model bundle."""
	if output_path.exists():
		shutil.rmtree(output_path)
	output_path.mkdir(parents=True)
	tokenizer.save_pretrained(output_path)
	shutil.copy2(merged_path / "config.json", output_path / "config.json")

	# Transformers.js resolves seq2seq model files from this directory.
	onnx_path = output_path / "onnx"
	command = [
		"optimum-cli",
		"export",
		"onnx",
		"--model",
		str(merged_path),
		"--task",
		"text2text-generation-with-past",
		"--dtype",
		precision,
		"--atol",
		"0.05",
		str(onnx_path),
	]
	subprocess.run(command, check=True)
	shutil.copy2(onnx_path / "generation_config.json", output_path / "generation_config.json")

	# Transformers.js uses the merged decoder graph, not the two source graphs.
	for redundant_model in ("decoder_model.onnx", "decoder_with_past_model.onnx"):
		(onnx_path / redundant_model).unlink(missing_ok=True)

	model_dtype = "float16" if precision == "fp16" else "float32"
	for config_path in (output_path / "config.json", onnx_path / "config.json"):
		config = json.loads(config_path.read_text())
		config["dtype"] = model_dtype
		config_path.write_text(json.dumps(config, indent=2) + "\n")

	shutil.copy2(dictionary_path, output_path / "euphemism_dict.json")
	(output_path / "beepbot.json").write_text(
		json.dumps(
			{
				"format": "onnx",
				"task": "text2text-generation-with-past",
				"runtime": "onnxruntime-web",
				"execution_provider": "webgpu" if precision == "fp16" else "wasm",
				"precision": precision,
			},
			indent=2,
		)
		+ "\n"
	)


def export_models(
	adapter_path: Path,
	base_model: Path,
	dictionary_path: Path,
	webgpu_output_path: Path,
	wasm_output_path: Path,
) -> None:
	"""Merge LoRA weights and export bundles for both browser runtimes."""
	with tempfile.TemporaryDirectory(prefix="beepbot-merged-") as temporary_directory:
		merged_path = Path(temporary_directory)
		model, tokenizer = load_for_inference(str(adapter_path), str(base_model))
		merged_model = model.merge_and_unload()
		merged_model.save_pretrained(merged_path, safe_serialization=True)
		export_bundle(merged_path, tokenizer, dictionary_path, webgpu_output_path, "fp16")
		export_bundle(merged_path, tokenizer, dictionary_path, wasm_output_path, "fp32")


def main() -> None:
	parser = argparse.ArgumentParser(
		description="Export Beep Bot for ONNX Runtime Web with WebGPU",
	)
	parser.add_argument(
		"--adapter",
		type=Path,
		default=Path("../../output/bart-detox-childfriendly/final_adapter"),
	)
	parser.add_argument(
		"--base-model",
		type=Path,
		default=Path("../../output/bart-base"),
	)
	parser.add_argument(
		"--dictionary",
		type=Path,
		default=Path("data/euphemism_dict.json"),
	)
	parser.add_argument(
		"--webgpu-output",
		type=Path,
		default=Path("../web/public/models/beepbot"),
	)
	parser.add_argument(
		"--wasm-output",
		type=Path,
		default=Path("../web/public/models/beepbot-wasm"),
	)
	args = parser.parse_args()

	export_models(
		args.adapter.resolve(),
		args.base_model.resolve(),
		args.dictionary.resolve(),
		args.webgpu_output.resolve(),
		args.wasm_output.resolve(),
	)


if __name__ == "__main__":
	main()
