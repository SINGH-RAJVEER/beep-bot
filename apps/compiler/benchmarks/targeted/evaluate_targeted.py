"""Evaluate authored slices without choosing individual cases by their outcomes."""
import argparse
from collections import defaultdict
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import unicodedata

from huggingface_hub import snapshot_download
from peft import PeftModel
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BartForConditionalGeneration

from slm.postprocess import EuphemismPostProcessor

IDS = {"adapter": "RajveeerSingh/beepbot", "base": "facebook/bart-base",
       "classifier": "s-nlp/roberta_toxicity_classifier"}
REVS = {"adapter": "06734467b03cf898b9afff54fa566c1dc1d8b3be",
        "base": "aadd2ab0ae0c8268c7c9693540e9904811f36177",
        "classifier": "048c25bb1e199b98802784f96325f4840f22145d"}
GEN = dict(max_length=128, num_beams=4, early_stopping=True, no_repeat_ngram_size=3)


def words(text):
    return re.findall(r"[\w]+(?:'[\w]+)?", unicodedata.normalize("NFKC", text).casefold().replace("’", "'"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--dictionary", type=Path, default=Path("data/euphemism_dict.json"))
    p.add_argument("--local-adapter", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    with args.input.open(newline="") as stream:
        rows = list(csv.reader(stream, delimiter="\t"))
    assert rows and all(len(row) >= 2 and row[0] and row[1] for row in rows)
    assert len({tuple(words(row[1])) for row in rows}) == len(rows), "Duplicate inputs"
    inputs = [row[1] for row in rows]
    processor = EuphemismPostProcessor(args.dictionary)
    adapter = args.local_adapter or (Path(snapshot_download(
        IDS["adapter"], revision=REVS["adapter"], allow_patterns="adapter/*")) / "adapter")
    tokenizer = AutoTokenizer.from_pretrained(adapter, trust_remote_code=False)
    base = BartForConditionalGeneration.from_pretrained(
        IDS["base"], revision=REVS["base"], use_safetensors=True)
    model = PeftModel.from_pretrained(base, adapter).merge_and_unload().eval()
    raw = []
    with torch.inference_mode():
        for i in range(0, len(rows), 8):
            batch = tokenizer(inputs[i:i+8], truncation=True, padding=True,
                              max_length=128, return_tensors="pt")
            raw.extend(tokenizer.batch_decode(model.generate(**batch, **GEN), skip_special_tokens=True))
    del model, base
    print("Generated all outputs", flush=True)
    tok = AutoTokenizer.from_pretrained(IDS["classifier"], revision=REVS["classifier"], trust_remote_code=False)
    classifier = AutoModelForSequenceClassification.from_pretrained(
        IDS["classifier"], revision=REVS["classifier"]).eval()
    neutral = next(int(i) for i, label in classifier.config.id2label.items() if label.casefold() == "neutral")
    result = {"input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
              "dictionary_sha256": hashlib.sha256(args.dictionary.read_bytes()).hexdigest(),
              "models": IDS, "revisions": REVS, "generation": GEN,
              "packages": {k: importlib.metadata.version(k) for k in ("torch", "transformers", "peft")},
              "cases": [{"slice": row[0], "input": row[1]} for row in rows]}
    comparisons = {"original": inputs, "dictionary_only": list(map(processor.process, inputs)),
                   "bart_raw": raw, "bart_plus_dictionary": list(map(processor.process, raw))}
    summary = defaultdict(dict)
    for name, output in comparisons.items():
        preds = []
        with torch.inference_mode():
            for i in range(0, len(rows), 16):
                batch = tok(output[i:i+16], truncation=True, padding=True,
                            max_length=512, return_tensors="pt")
                preds.extend(classifier(**batch).logits.argmax(-1).eq(neutral).tolist())
        for row, text, pred, case in zip(rows, output, preds, result["cases"], strict=True):
            group = summary[row[0]].setdefault(name, dict(n=0, classifier_neutral=0,
                classifier_toxic_to_neutral=0, no_dictionary_match=0,
                changed=0, lexical_cleanup=0))
            group["n"] += 1
            group["classifier_neutral"] += pred
            group["classifier_toxic_to_neutral"] += pred and not case.get("original", {}).get("classifier_neutral", pred)
            no_match = not processor.contains_toxic(text)
            group["no_dictionary_match"] += no_match
            changed = words(text) != words(row[1])
            group["changed"] += changed
            record = dict(output=text, classifier_neutral=pred, no_dictionary_match=no_match, changed=changed)
            if len(row) >= 3:
                # Pre-authored acceptable whole outputs; normalize case and punctuation only.
                accept = no_match and any(words(text) == words(reference) for reference in row[2:])
                group["exact_acceptable_rewrite"] = group.get("exact_acceptable_rewrite", 0) + accept
                record["exact_acceptable_rewrite"] = accept
            scrubbed = processor.pattern.sub("", row[1])
            output_words = words(text)
            # Verify the original non-dictionary tokens survive in order; this is
            # a lexical check, not a guarantee that added text preserves meaning.
            remaining = iter(output_words)
            preserved = all(any(actual == expected for actual in remaining) for expected in words(scrubbed))
            lexical = bool(processor.contains_toxic(row[1]) and no_match and preserved and changed)
            group["lexical_cleanup"] += lexical
            record["lexical_cleanup"] = lexical
            case[name] = record
    result["slices"] = summary
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
