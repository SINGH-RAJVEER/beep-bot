#!/usr/bin/env python3
"""Evaluate every eligible distinct source in the pinned English TextDetox split."""
import argparse
from collections import defaultdict
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import unicodedata

from huggingface_hub import hf_hub_download, snapshot_download
from peft import PeftModel
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BartForConditionalGeneration

from slm.postprocess import EuphemismPostProcessor

ASSETS = {
    "adapter": ("RajveeerSingh/beepbot", "06734467b03cf898b9afff54fa566c1dc1d8b3be"),
    "base": ("facebook/bart-base", "aadd2ab0ae0c8268c7c9693540e9904811f36177"),
    "classifier": ("s-nlp/roberta_toxicity_classifier", "048c25bb1e199b98802784f96325f4840f22145d"),
    "paradetox": ("s-nlp/paradetox", "958b799a4c3a7c16463632465aaaa8ad083235a8"),
    "textdetox": ("textdetox/multilingual_paradetox", "53eb3f15382ac581087e9468c0929f9cac8ad3e4"),
}
GEN = dict(max_length=128, num_beams=4, early_stopping=True, no_repeat_ngram_size=3)


def fetch_data(key, filename):
    repo, revision = ASSETS[key]
    return Path(hf_hub_download(repo, filename, revision=revision, repo_type="dataset"))


def words(s):
    return tuple(re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold()))


def grams(seq):
    return set(zip(seq, seq[1:], seq[2:], seq[3:], seq[4:]))


def select():
    para = fetch_data("paradetox", "train.tsv")
    english = fetch_data("textdetox", "data/en-00000-of-00001.parquet")
    with para.open(encoding="utf-8", newline="") as f:
        prior = {words(r["en_toxic_comment"]) for r in csv.DictReader(f, delimiter="\t")}
    seen, prior_grams, index = set(), [], defaultdict(set)
    for text in sorted(prior):
        g = grams(text)
        if not g:
            continue
        for token_window in g:
            index[token_window].add(len(prior_grams))
        prior_grams.append(g)
    rows = pq.read_table(english, columns=["toxic_sentence", "neutral_sentence"]).to_pylist()
    counts = dict(original_rows=len(rows), blank=0, duplicate=0, exact_overlap=0, near_overlap=0)
    kept = []
    for row in rows:
        source, ref = row["toxic_sentence"], row["neutral_sentence"]
        if not source or not ref or not words(source) or not words(ref):
            counts["blank"] += 1
            continue
        w = words(source)
        if w in seen:
            counts["duplicate"] += 1
            continue
        seen.add(w)
        if w in prior:
            counts["exact_overlap"] += 1
            continue
        g = grams(w)
        candidates = {i for window in g for i in index.get(window, ())}
        if any(5 * len(g & prior_grams[i]) >= 4 * min(len(g), len(prior_grams[i]))
               for i in candidates):
            counts["near_overlap"] += 1
            continue
        kept.append((source, ref))
    counts["eligible"] = len(kept)
    assert len(rows) == sum(v for k, v in counts.items() if k != "original_rows")
    return kept, counts, {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in (para, english)}


def wilson(success, n):
    if not n:
        return None
    z = 1.95996398454
    rate = success / n
    denom = 1 + z*z/n
    mid = (rate + z*z/(2*n))/denom
    delta = z*(rate*(1-rate)/n + z*z/(4*n*n))**0.5/denom
    return [round(mid - delta, 6), round(mid + delta, 6)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--local-adapter", type=Path, help="Tokenizer bundle; also supplies LoRA weights unless --base-only")
    p.add_argument("--base-only", action="store_true", help="Use plain BART weights without loading the LoRA adapter")
    p.add_argument("--dictionary", type=Path, default=Path("data/euphemism_dict.json"))
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=16)
    a = p.parse_args()
    if min(a.threads, a.batch_size) < 1:
        p.error("threads and batch size must be positive")
    torch.set_num_threads(a.threads)
    torch.manual_seed(42)
    examples, counts, data_sha = select()
    inputs, human = map(list, zip(*examples, strict=True))
    print("Selection:", json.dumps(counts), flush=True)
    adapter_id, adapter_rev = ASSETS["adapter"]
    adapter = a.local_adapter or (Path(snapshot_download(
        adapter_id, revision=adapter_rev, allow_patterns="adapter/*")) / "adapter")
    tokenizer = AutoTokenizer.from_pretrained(adapter, trust_remote_code=False)
    base_id, base_rev = ASSETS["base"]
    base = BartForConditionalGeneration.from_pretrained(
        base_id, revision=base_rev, use_safetensors=True)
    # Use the same tokenizer and generation settings to isolate the weight change.
    model = base.eval() if a.base_only else PeftModel.from_pretrained(base, adapter).merge_and_unload().eval()
    processor = EuphemismPostProcessor(a.dictionary)
    raw = []
    with torch.inference_mode():
        for start in range(0, len(inputs), a.batch_size):
            batch = tokenizer(inputs[start:start+a.batch_size], truncation=True,
                              padding=True, max_length=128, return_tensors="pt")
            raw.extend(tokenizer.batch_decode(model.generate(**batch, **GEN), skip_special_tokens=True))
            print(f"Generated {len(raw)}/{len(inputs)}", flush=True)
    del model, base

    classifier_id, classifier_rev = ASSETS["classifier"]
    ctok = AutoTokenizer.from_pretrained(classifier_id, revision=classifier_rev, trust_remote_code=False)
    classifier = AutoModelForSequenceClassification.from_pretrained(
        classifier_id, revision=classifier_rev).eval()
    neutral = next(int(i) for i, label in classifier.config.id2label.items() if label.casefold() == "neutral")

    final = list(map(processor.process, raw))
    variants = {"original": inputs, "human_reference": human,
                "dictionary_only": list(map(processor.process, inputs)),
                "bart_raw": raw, "bart_plus_dictionary": final}
    if a.base_only:
        variants = {"original": inputs, "bart_base_raw": raw, "bart_base_plus_dictionary": final}
    masks = {"all": list(range(len(inputs))),
             "dictionary_match_in_source": [i for i, s in enumerate(inputs) if processor.contains_toxic(s)],
             "no_dictionary_match_in_source": [i for i, s in enumerate(inputs) if not processor.contains_toxic(s)]}
    output = {s: {} for s in masks}
    original_neutral = None
    for name, values in variants.items():
        preds = []
        with torch.inference_mode():
            for start in range(0, len(values), a.batch_size):
                batch = ctok(values[start:start+a.batch_size], truncation=True,
                             padding=True, max_length=512, return_tensors="pt")
                preds.extend(classifier(**batch).logits.argmax(-1).eq(neutral).tolist())
        if original_neutral is None:
            original_neutral = preds
        assert len(preds) == len(inputs)
        for s, indices in masks.items():
            n = len(indices)
            passed = sum(preds[i] for i in indices)
            flagged = [i for i in indices if not original_neutral[i]]
            converted = sum(preds[i] for i in flagged)
            output[s][name] = dict(
                n=n, classifier_neutral=passed, classifier_neutral_ci95=wilson(passed, n),
                originally_flagged_n=len(flagged), flagged_to_neutral=converted,
                residual_dictionary_match=sum(processor.contains_toxic(values[i]) for i in indices),
                unchanged_after_token_normalization=sum(words(values[i]) == words(inputs[i]) for i in indices),
            )
        print(name, json.dumps(output["all"][name]), flush=True)

    obj = dict(base_only=a.base_only, adapter_weights_loaded=not a.base_only, assets=ASSETS, data_sha256=data_sha, selection=counts, generation=GEN,
               batch_size=a.batch_size, torch_threads=a.threads,
               dictionary_sha256=hashlib.sha256(a.dictionary.read_bytes()).hexdigest(),
               packages={n: importlib.metadata.version(n) for n in
                         ("torch", "transformers", "peft", "pyarrow", "huggingface-hub")},
               variants_by_slice=output,
               regex_changed_outputs=sum(x != y for x, y in zip(raw, final, strict=True)))
    a.out.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
