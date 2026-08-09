"""Export the merged BART adapter for browser inference with ONNX Runtime Web."""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from slm.model import load_for_inference


def export_model(
	adapter_path: Path,
	base_model: Path,
	dictionary_path: Path,
	output_path: Path,
) -> None:
	"""Merge LoRA weights and write an ONNX Runtime Web model bundle."""
	if output_path.exists():
		shutil.rmtree(output_path)
	output_path.mkdir(parents=True)

	with tempfile.TemporaryDirectory(prefix="beepbot-merged-") as temporary_directory:
		merged_path = Path(temporary_directory)
		model, tokenizer = load_for_inference(str(adapter_path), str(base_model))
		merged_model = model.merge_and_unload()
		merged_model.save_pretrained(merged_path, safe_serialization=True)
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
			"fp16",
			"--atol",
			"0.05",
			str(onnx_path),
		]
		subprocess.run(command, check=True)
		shutil.copy2(onnx_path / "generation_config.json", output_path / "generation_config.json")

		# Transformers.js uses the merged decoder graph, not the two source graphs.
		for redundant_model in ("decoder_model.onnx", "decoder_with_past_model.onnx"):
			(onnx_path / redundant_model).unlink(missing_ok=True)

		shutil.copy2(dictionary_path, output_path / "euphemism_dict.json")
		(output_path / "beepbot.json").write_text(
			json.dumps(
				{
					"format": "onnx",
					"task": "text2text-generation-with-past",
					"runtime": "onnxruntime-web",
					"execution_provider": "webgpu",
					"precision": "fp16",
				},
				indent=2,
			)
			+ "\n"
		)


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
		"--output",
		type=Path,
		default=Path("../web/public/models/beepbot"),
	)
	args = parser.parse_args()

	export_model(
		args.adapter.resolve(),
		args.base_model.resolve(),
		args.dictionary.resolve(),
		args.output.resolve(),
	)


if __name__ == "__main__":
	main()
