"""Download ParaDetox + TextDetox data, run child-friendly augmentation, and save splits."""

import json
import sys
from pathlib import Path

from datasets import DatasetDict, Dataset, load_dataset

# Add data/ to path so we can import augmentation module
sys.path.insert(0, str(Path(__file__).parent))
from augment_childfriendly import augment_dataset, load_euphemism_dict

DATA_DIR = Path(__file__).parent
PROCESSED_DIR = DATA_DIR / "processed"
EUPHEMISM_DICT_PATH = DATA_DIR / "euphemism_dict.json"


def load_paradetox() -> list[dict[str, str]]:
    """Load s-nlp/paradetox and flatten to (toxic, neutral) pairs."""
    ds = load_dataset("s-nlp/paradetox", split="train")
    pairs = []
    for row in ds:
        toxic = row["en_toxic_comment"]
        # paradetox has multiple neutral references; use each as a separate pair
        for neutral in row["en_neutral_comment"]:
            if neutral and neutral.strip():
                pairs.append({
                    "input_text": toxic.strip(),
                    "target_text": neutral.strip(),
                })
    return pairs


def load_textdetox_en() -> list[dict[str, str]]:
    """Load English subset from textdetox/multilingual_paradetox."""
    try:
        ds = load_dataset("textdetox/multilingual_paradetox", split="train")
        pairs = []
        for row in ds:
            if row.get("lang") == "en" or row.get("language") == "en":
                toxic = row.get("toxic_sentence") or row.get("toxic", "")
                neutral = row.get("neutral_sentence") or row.get("neutral", "")
                if toxic and neutral:
                    pairs.append({
                        "input_text": toxic.strip(),
                        "target_text": neutral.strip(),
                    })
        return pairs
    except Exception as e:
        print(f"Warning: Could not load textdetox/multilingual_paradetox: {e}")
        print("Continuing with ParaDetox only.")
        return []


def main():
    print("Loading euphemism dictionary...")
    euphemism_dict = load_euphemism_dict(EUPHEMISM_DICT_PATH)
    print(f"  {len(euphemism_dict)} entries")

    print("Loading ParaDetox...")
    paradetox_pairs = load_paradetox()
    print(f"  {len(paradetox_pairs)} pairs")

    print("Loading TextDetox EN...")
    textdetox_pairs = load_textdetox_en()
    print(f"  {len(textdetox_pairs)} pairs")

    all_pairs = paradetox_pairs + textdetox_pairs
    print(f"Total raw pairs: {len(all_pairs)}")

    print("Running child-friendly augmentation...")
    augmented = augment_dataset(all_pairs, euphemism_dict, seed=42)
    print(f"Total augmented pairs: {len(augmented)}")

    # Shuffle and split 90/5/5
    import random
    rng = random.Random(42)
    rng.shuffle(augmented)

    n = len(augmented)
    n_val = max(1, int(n * 0.05))
    n_test = max(1, int(n * 0.05))
    n_train = n - n_val - n_test

    train_data = augmented[:n_train]
    val_data = augmented[n_train : n_train + n_val]
    test_data = augmented[n_train + n_val :]

    print(f"Split: train={len(train_data)}, val={len(val_data)}, test={len(test_data)}")

    # Save as HuggingFace DatasetDict
    ds_dict = DatasetDict({
        "train": Dataset.from_list(train_data),
        "validation": Dataset.from_list(val_data),
        "test": Dataset.from_list(test_data),
    })

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ds_dict.save_to_disk(str(PROCESSED_DIR))
    print(f"Saved to {PROCESSED_DIR}")

    # Print some samples for inspection
    print("\n--- Sample augmented pairs ---")
    for i, pair in enumerate(train_data[:10]):
        print(f"\n[{i+1}]")
        print(f"  IN:  {pair['input_text']}")
        print(f"  OUT: {pair['target_text']}")


if __name__ == "__main__":
    main()
