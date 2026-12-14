#!/usr/bin/env python3
"""Measure BeepBot's toxicity classifier pass rate on a reconstructed test subset.

Run from apps/compiler with its Python dependencies installed:
    PYTHONPATH=src python scripts/evaluate_sta.py --out eval_sta.json
The output contains aggregate counts and model/dataset revisions, not source text.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import sys
import unicodedata

from datasets import load_dataset
from huggingface_hub import HfApi, snapshot_download
from peft import PeftModel
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BartForConditionalGeneration

from slm.postprocess import EuphemismPostProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
import prepare_dataset as prep


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def sta_counts(tokenizer, classifier, texts, label_id, device, batch_size):
    count = 0
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(texts[start:start + batch_size], padding=True,
                          truncation=True, max_length=512, return_tensors="pt").to(device)
        with torch.inference_mode():
            predicted = classifier(**batch).logits.argmax(dim=-1)
        count += int((predicted == label_id).sum().item())
    return {"non_toxic": count, "n": len(texts), "rate": round(count / len(texts), 6)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-samples", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--revision-file", type=Path, help="Reuse the revisions field in a prior result")
    p.add_argument("--local-adapter", type=Path, help="Use the pinned adapter already downloaded")
    args = p.parse_args()
    if min(args.max_samples, args.batch_size, args.threads) < 1:
        p.error("sample size, batch size, and thread count must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    device = "cpu"

    ids = {
        "adapter": "RajveeerSingh/beepbot",
        "base": "facebook/bart-base",
        "classifier": "s-nlp/roberta_toxicity_classifier",
        "paradetox": "s-nlp/paradetox",
        "textdetox": "textdetox/multilingual_paradetox",
    }
    api = HfApi()
    if args.revision_file:
        rev = json.loads(args.revision_file.read_text())["revisions"]
    else:
        rev = {"adapter": "06734467b03cf898b9afff54fa566c1dc1d8b3be"}
        for key in ("base", "classifier"):
            rev[key] = api.model_info(ids[key]).sha
        for key in ("paradetox", "textdetox"):
            rev[key] = api.dataset_info(ids[key]).sha
    if not all(rev.get(key) for key in ids):
        raise RuntimeError("A model or dataset revision is missing")
    print("Pinned assets:", json.dumps(rev), flush=True)

    dataset_revisions = {ids[key]: rev[key] for key in ("paradetox", "textdetox")}
    prep.load_dataset = lambda name, **kwargs: load_dataset(
        name, revision=dataset_revisions[name], **kwargs
    )
    dictionary = ROOT / "data" / "euphemism_dict.json"
    a = prep.load_paradetox()
    b = prep.load_textdetox_en()
    pairs = prep.augment_dataset(a + b, prep.load_euphemism_dict(dictionary), seed=42)
    random.Random(42).shuffle(pairs)
    n_part = max(1, int(len(pairs) * 0.05))
    development = pairs[:-n_part]
    test = pairs[-n_part:]
    train = pairs[:-2*n_part]
    train_keys = {normalize(x["input_text"]) for x in train}
    dev_keys = {normalize(x["input_text"]) for x in development}
    unseen = {}
    for row in test:
        key = normalize(row["input_text"])
        if key and key not in dev_keys:
            unseen.setdefault(key, row["input_text"])
    eligible = list(unseen.values())
    inputs = random.Random(20261214).sample(eligible, min(args.max_samples, len(eligible)))
    if not inputs:
        raise RuntimeError("No eligible test inputs after source overlap filtering")
    counts = {
        "paradetox_rows": len(a), "textdetox_english_rows": len(b),
        "augmented_rows": len(pairs), "test_rows": len(test),
        "test_rows_overlapping_train_by_normalized_input": sum(normalize(x["input_text"]) in train_keys for x in test),
        "test_rows_overlapping_train_or_validation_by_normalized_input": sum(normalize(x["input_text"]) in dev_keys for x in test),
        "eligible_unique_inputs": len(eligible), "evaluated_unique_inputs": len(inputs),
    }
    print("Sample:", json.dumps(counts), flush=True)

    adapter = args.local_adapter
    if adapter is None:
        snapshot = snapshot_download(ids["adapter"], revision=rev["adapter"], allow_patterns="adapter/*")
        adapter = Path(snapshot) / "adapter"
    tokenizer = AutoTokenizer.from_pretrained(adapter, trust_remote_code=False)
    base = BartForConditionalGeneration.from_pretrained(ids["base"], revision=rev["base"], use_safetensors=True)
    model = PeftModel.from_pretrained(base, adapter).merge_and_unload().to(device).eval()
    processor = EuphemismPostProcessor(dictionary)
    raw = []
    for start in range(0, len(inputs), args.batch_size):
        batch = tokenizer(inputs[start:start + args.batch_size], truncation=True,
                          padding=True, max_length=128, return_tensors="pt").to(device)
        with torch.inference_mode():
            tokens = model.generate(**batch, max_length=128, num_beams=4,
                                    early_stopping=True, no_repeat_ngram_size=3)
        raw.extend(tokenizer.batch_decode(tokens, skip_special_tokens=True))
        print(f"Generated {len(raw)}/{len(inputs)}", flush=True)
    del model, base

    classifier_tokenizer = AutoTokenizer.from_pretrained(ids["classifier"], revision=rev["classifier"], trust_remote_code=False)
    classifier = AutoModelForSequenceClassification.from_pretrained(
        ids["classifier"], revision=rev["classifier"]
    ).to(device).eval()
    ids_by_label = {label.casefold(): int(i) for i, label in classifier.config.id2label.items()}
    if "neutral" not in ids_by_label:
        raise RuntimeError("Classifier does not have a neutral label")
    metrics = {}
    for name, texts in {
        "original_input": inputs,
        "dictionary_only": [processor.process(s) for s in inputs],
        "bart_lora_raw": raw,
        "bart_lora_plus_dictionary": [processor.process(s) for s in raw],
    }.items():
        metrics[name] = sta_counts(classifier_tokenizer, classifier, texts, ids_by_label["neutral"], device, args.batch_size)
        print(name, json.dumps(metrics[name]), flush=True)
    result = {
        "revisions": rev, "dataset_counts": counts, "style_transfer_accuracy": metrics,
        "dictionary_sha256": hashlib.sha256(dictionary.read_bytes()).hexdigest(),
        "sample_seed": 20261214, "device": device, "batch_size": args.batch_size,
        "generation": {"max_length": 128, "num_beams": 4, "early_stopping": True, "no_repeat_ngram_size": 3},
        "packages": {k: importlib.metadata.version(k) for k in ("torch", "transformers", "datasets", "peft", "huggingface_hub")},
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("Saved aggregate results:", args.out, flush=True)


if __name__ == "__main__":
    main()

