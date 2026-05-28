import argparse

import torch

from slm.model import load_for_inference
from slm.postprocess import EuphemismPostProcessor


class Detoxifier:
    """End-to-end detoxification: BART generation + euphemism post-processing."""

    def __init__(
        self,
        adapter_path: str,
        euphemism_dict_path: str = "data/euphemism_dict.json",
        base_model: str = "facebook/bart-base",
        device: str | None = None,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self.model, self.tokenizer = load_for_inference(adapter_path, base_model)
        self.model.to(self.device)
        if self.device.startswith("cuda"):
            self.model.half()
        self.postprocessor = EuphemismPostProcessor(euphemism_dict_path)

    def detoxify(
        self,
        text: str,
        num_beams: int = 4,
        max_length: int = 128,
    ) -> str:
        """Rewrite a single text input to be child-friendly.

        Args:
            text: Input text that may contain profanity.
            num_beams: Beam search width.
            max_length: Maximum output length in tokens.

        Returns:
            Child-friendly rewritten text.
        """
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=max_length,
            truncation=True,
        ).to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_length=max_length,
                num_beams=num_beams,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )

        raw_output = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)

        # Safety net: ensure no toxic words slip through
        return self.postprocessor.process(raw_output)

    def detoxify_batch(
        self,
        texts: list[str],
        num_beams: int = 4,
        max_length: int = 128,
        batch_size: int = 16,
    ) -> list[str]:
        """Rewrite a batch of texts to be child-friendly."""
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                max_length=max_length,
                truncation=True,
                padding=True,
            ).to(self.device)

            with torch.no_grad():
                output_ids = self.model.generate(
                    **inputs,
                    max_length=max_length,
                    num_beams=num_beams,
                    early_stopping=True,
                    no_repeat_ngram_size=3,
                )

            for ids in output_ids:
                raw = self.tokenizer.decode(ids, skip_special_tokens=True)
                results.append(self.postprocessor.process(raw))

        return results


def main():
    parser = argparse.ArgumentParser(description="Detoxify text interactively")
    parser.add_argument(
        "--adapter", type=str, required=True,
        help="Path to the LoRA adapter directory",
    )
    parser.add_argument(
        "--dict", type=str, default="data/euphemism_dict.json",
        help="Path to euphemism dictionary",
    )
    parser.add_argument(
        "--base-model", type=str, default="facebook/bart-base",
    )
    args = parser.parse_args()

    print("Loading model...")
    detoxifier = Detoxifier(args.adapter, args.dict, args.base_model)
    print("Ready. Type a sentence (Ctrl+C to quit):\n")

    try:
        while True:
            text = input("> ").strip()
            if not text:
                continue
            result = detoxifier.detoxify(text)
            print(f"  -> {result}\n")
    except (KeyboardInterrupt, EOFError):
        print("\nBye!")


if __name__ == "__main__":
    main()
