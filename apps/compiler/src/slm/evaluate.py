"""Evaluation metrics for child-friendly text detoxification.

Metrics:
- STA (Style Transfer Accuracy): fraction of outputs classified as non-toxic
- SIM (Semantic Similarity): cosine similarity between input and output embeddings
- FL (Fluency): fraction of outputs classified as fluent by CoLA model
- CF (Child-Friendliness): fraction of outputs with zero toxic dictionary hits
- J (Joint): STA * SIM * FL
"""

import argparse
import json
from pathlib import Path

import torch
from datasets import load_from_disk
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

from slm.inference import Detoxifier
from slm.postprocess import EuphemismPostProcessor


def compute_sta(texts: list[str], batch_size: int = 32) -> float:
    """Style Transfer Accuracy using s-nlp/roberta_toxicity_classifier."""
    classifier = pipeline(
        "text-classification",
        model="s-nlp/roberta_toxicity_classifier",
        device=0 if torch.cuda.is_available() else -1,
        batch_size=batch_size,
    )
    results = classifier(texts, truncation=True, max_length=512)
    # Label "neutral" means non-toxic
    non_toxic = sum(1 for r in results if r["label"] == "neutral")
    return non_toxic / len(texts)


def compute_sim(
    inputs: list[str], outputs: list[str], batch_size: int = 32
) -> float:
    """Semantic Similarity using sentence-transformers."""
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    if torch.cuda.is_available():
        model = model.to("cuda")

    input_embs = model.encode(inputs, batch_size=batch_size, convert_to_tensor=True)
    output_embs = model.encode(outputs, batch_size=batch_size, convert_to_tensor=True)

    # Cosine similarity per pair
    cos_sims = torch.nn.functional.cosine_similarity(input_embs, output_embs, dim=1)
    return cos_sims.mean().item()


def compute_fl(texts: list[str], batch_size: int = 32) -> float:
    """Fluency using CoLA acceptability classifier."""
    classifier = pipeline(
        "text-classification",
        model="textattack/roberta-base-CoLA",
        device=0 if torch.cuda.is_available() else -1,
        batch_size=batch_size,
    )
    results = classifier(texts, truncation=True, max_length=512)
    # Label "LABEL_1" = acceptable
    fluent = sum(1 for r in results if r["label"] == "LABEL_1")
    return fluent / len(texts)


def compute_cf(
    texts: list[str], euphemism_dict_path: str = "data/euphemism_dict.json"
) -> float:
    """Child-Friendliness: fraction of outputs with no toxic dictionary matches."""
    pp = EuphemismPostProcessor(euphemism_dict_path)
    clean = sum(1 for t in texts if not pp.contains_toxic(t))
    return clean / len(texts)


def evaluate(
    adapter_path: str,
    data_path: str = "data/processed",
    euphemism_dict_path: str = "data/euphemism_dict.json",
    split: str = "test",
    max_samples: int | None = None,
    batch_size: int = 32,
) -> dict[str, float]:
    """Run full evaluation and return all metrics."""
    # Load test data
    dataset = load_from_disk(data_path)
    test_ds = dataset[split]
    if max_samples:
        test_ds = test_ds.select(range(min(max_samples, len(test_ds))))

    inputs = test_ds["input_text"]
    references = test_ds["target_text"]

    # Generate outputs
    print(f"Generating outputs for {len(inputs)} examples...")
    detoxifier = Detoxifier(adapter_path, euphemism_dict_path)

    # Get raw outputs (before post-processing) for CF metric
    raw_outputs = []
    final_outputs = []
    for i in range(0, len(inputs), batch_size):
        batch = inputs[i : i + batch_size]
        batch_inputs = detoxifier.tokenizer(
            batch, return_tensors="pt", max_length=128, truncation=True, padding=True
        ).to(detoxifier.device)

        with torch.no_grad():
            output_ids = detoxifier.model.generate(
                **batch_inputs,
                max_length=128,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )

        for ids in output_ids:
            raw = detoxifier.tokenizer.decode(ids, skip_special_tokens=True)
            raw_outputs.append(raw)
            final_outputs.append(detoxifier.postprocessor.process(raw))

    # Compute metrics
    print("Computing STA...")
    sta = compute_sta(final_outputs, batch_size)

    print("Computing SIM...")
    sim = compute_sim(inputs, final_outputs, batch_size)

    print("Computing FL...")
    fl = compute_fl(final_outputs, batch_size)

    print("Computing CF (on raw model outputs, before post-processing)...")
    cf = compute_cf(raw_outputs, euphemism_dict_path)

    j = sta * sim * fl

    metrics = {
        "STA": round(sta, 4),
        "SIM": round(sim, 4),
        "FL": round(fl, 4),
        "CF": round(cf, 4),
        "J": round(j, 4),
        "num_samples": len(inputs),
    }

    print("\n--- Evaluation Results ---")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # Print some example outputs
    print("\n--- Sample Outputs ---")
    for i in range(min(5, len(inputs))):
        print(f"\n  IN:  {inputs[i]}")
        print(f"  RAW: {raw_outputs[i]}")
        print(f"  OUT: {final_outputs[i]}")
        print(f"  REF: {references[i]}")

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=str, required=True)
    parser.add_argument("--data", type=str, default="data/processed")
    parser.add_argument("--dict", type=str, default="data/euphemism_dict.json")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    metrics = evaluate(
        args.adapter, args.data, args.dict, args.split, args.max_samples, args.batch_size
    )

    # Save metrics
    out_path = Path(args.adapter).parent / "eval_metrics.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to {out_path}")


if __name__ == "__main__":
    main()
