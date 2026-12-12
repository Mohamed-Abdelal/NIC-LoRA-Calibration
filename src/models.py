"""Backbone & LoRA model factory supporting full fine-tuning and arbitrary-rank LoRA."""
from __future__ import annotations

from typing import Any

import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification


def infer_lora_target_modules(model_name: str) -> list[str]:
    """Return canonical attention Q/V projection layer names for each encoder family."""
    low = model_name.lower()
    if "deberta" in low:
        return ["query_proj", "value_proj"]
    if "distilbert" in low:
        return ["q_lin", "v_lin"]
    # RoBERTa / BERT / CamemBERT / Electra default
    return ["query", "value"]


def build_classifier(
    model_name: str,
    num_classes: int,
    adapter_mode: str = "lora",
    lora_r: int = 8,
    lora_alpha: int | None = None,
    lora_dropout: float = 0.05,
    lora_target_modules: list[str] | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Build either a full fine-tuning or LoRA sequence classifier + parameter counts."""
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_classes,
    )

    if adapter_mode == "lora":
        targets = lora_target_modules or infer_lora_target_modules(model_name)
        alpha = lora_alpha if lora_alpha is not None else 2 * lora_r
        cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=int(lora_r),
            lora_alpha=int(alpha),
            lora_dropout=float(lora_dropout),
            target_modules=targets,
        )
        model = get_peft_model(model, cfg)
    elif adapter_mode != "full_ft":
        raise ValueError(f"Unknown adapter_mode '{adapter_mode}'; expected 'full_ft' or 'lora'")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    stats = {
        "model_name": model_name,
        "adapter_mode": adapter_mode,
        "lora_r": int(lora_r) if adapter_mode == "lora" else None,
        "lora_alpha": (int(lora_alpha) if lora_alpha is not None else 2 * int(lora_r))
        if adapter_mode == "lora"
        else None,
        "trainable_params": int(trainable),
        "total_params": int(total),
        "trainable_pct": round(100.0 * trainable / max(total, 1), 4),
    }
    return model, stats
