"""Model loading and LoRA wrapping for BART-base detoxification."""

from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoTokenizer, BartForConditionalGeneration


def load_model(config: dict) -> tuple[BartForConditionalGeneration, AutoTokenizer]:
    """Load BART-base and wrap with LoRA adapters.

    Args:
        config: Training configuration dict with LoRA hyperparameters.

    Returns:
        (model, tokenizer) tuple. Model has LoRA adapters applied.
    """
    base_model = config.get("base_model", "facebook/bart-base")

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = BartForConditionalGeneration.from_pretrained(base_model)

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=config.get("lora_r", 16),
        lora_alpha=config.get("lora_alpha", 32),
        lora_dropout=config.get("lora_dropout", 0.05),
        target_modules=config.get(
            "lora_target_modules",
            ["q_proj", "v_proj", "k_proj", "out_proj", "fc1", "fc2"],
        ),
        inference_mode=False,
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer


def load_for_inference(
    adapter_path: str, base_model: str = "facebook/bart-base"
) -> tuple[BartForConditionalGeneration, AutoTokenizer]:
    """Load a trained LoRA adapter for inference.

    Args:
        adapter_path: Path to the saved LoRA adapter directory.
        base_model: Base model identifier.

    Returns:
        (model, tokenizer) tuple in eval mode with FP16.
    """
    from peft import PeftModel

    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    model = BartForConditionalGeneration.from_pretrained(base_model)
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer
