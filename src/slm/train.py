import argparse
from pathlib import Path

import yaml
from datasets import load_from_disk
from transformers import (
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from slm.model import load_model


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def preprocess_fn(examples, tokenizer, max_source_length, max_target_length):
    inputs = tokenizer(
        examples["input_text"],
        max_length=max_source_length,
        truncation=True,
        padding=False,
    )
    targets = tokenizer(
        examples["target_text"],
        max_length=max_target_length,
        truncation=True,
        padding=False,
    )
    inputs["labels"] = targets["input_ids"]
    return inputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=str, default="configs/train_config.yaml",
        help="Path to training config YAML",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    # Load model + tokenizer with LoRA
    model, tokenizer = load_model(config)

    if config.get("gradient_checkpointing", False):
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()

    # Load preprocessed dataset
    data_path = config.get("data_path", "data/processed")
    dataset = load_from_disk(data_path)

    max_src = config.get("max_source_length", 128)
    max_tgt = config.get("max_target_length", 128)

    tokenized = dataset.map(
        lambda ex: preprocess_fn(ex, tokenizer, max_src, max_tgt),
        batched=True,
        remove_columns=["input_text", "target_text"],
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer, model=model, label_pad_token_id=-100
    )

    output_dir = config.get("output_dir", "output/bart-detox-childfriendly")

    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=config.get("num_epochs", 5),
        per_device_train_batch_size=config.get("per_device_train_batch_size", 16),
        per_device_eval_batch_size=config.get("per_device_eval_batch_size", 32),
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 2),
        learning_rate=config.get("learning_rate", 3e-4),
        lr_scheduler_type=config.get("lr_scheduler_type", "cosine"),
        warmup_ratio=config.get("warmup_ratio", 0.06),
        weight_decay=config.get("weight_decay", 0.01),
        fp16=config.get("fp16", True),
        gradient_checkpointing=config.get("gradient_checkpointing", False),
        dataloader_num_workers=config.get("dataloader_num_workers", 0),
        dataloader_pin_memory=config.get("dataloader_pin_memory", False),
        eval_strategy=config.get("eval_strategy", "steps"),
        eval_steps=config.get("eval_steps", 250),
        save_strategy=config.get("save_strategy", "steps"),
        save_steps=config.get("save_steps", 250),
        save_total_limit=config.get("save_total_limit", 3),
        logging_steps=config.get("logging_steps", 50),
        load_best_model_at_end=config.get("load_best_model_at_end", True),
        metric_for_best_model=config.get("metric_for_best_model", "eval_loss"),
        predict_with_generate=True,
        generation_max_length=config.get("generation_max_length", 128),
        generation_num_beams=config.get("generation_num_beams", 4),
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=data_collator,
        processing_class=tokenizer,
    )

    trainer.train()

    # Save final LoRA adapter
    final_path = Path(output_dir) / "final_adapter"
    model.save_pretrained(str(final_path))
    tokenizer.save_pretrained(str(final_path))
    print(f"Saved final adapter to {final_path}")


if __name__ == "__main__":
    main()
