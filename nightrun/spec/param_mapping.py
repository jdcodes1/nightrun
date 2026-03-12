"""Parameter mapping between ML frameworks.

Maps canonical parameter names to framework-specific names
for Axolotl, trl, Unsloth, and LLaMA-Factory.
"""
from typing import Optional

# Canonical name -> framework-specific name
PARAM_MAP: dict[str, dict[str, str]] = {
    "learning_rate": {
        "trl": "learning_rate",
        "axolotl": "learning_rate",
        "unsloth": "learning_rate",
        "llama_factory": "learning_rate",
    },
    "num_epochs": {
        "trl": "num_train_epochs",
        "axolotl": "num_epochs",
        "unsloth": "num_train_epochs",
        "llama_factory": "num_train_epochs",
    },
    "batch_size": {
        "trl": "per_device_train_batch_size",
        "axolotl": "micro_batch_size",
        "unsloth": "per_device_train_batch_size",
        "llama_factory": "per_device_train_batch_size",
    },
    "gradient_accumulation": {
        "trl": "gradient_accumulation_steps",
        "axolotl": "gradient_accumulation_steps",
        "unsloth": "gradient_accumulation_steps",
        "llama_factory": "gradient_accumulation_steps",
    },
    "warmup_steps": {
        "trl": "warmup_steps",
        "axolotl": "warmup_steps",
        "unsloth": "warmup_steps",
        "llama_factory": "warmup_steps",
    },
    "warmup_ratio": {
        "trl": "warmup_ratio",
        "axolotl": "warmup_ratio",
        "unsloth": "warmup_ratio",
        "llama_factory": "warmup_ratio",
    },
    "weight_decay": {
        "trl": "weight_decay",
        "axolotl": "weight_decay",
        "unsloth": "weight_decay",
        "llama_factory": "weight_decay",
    },
    "max_seq_length": {
        "trl": "max_seq_length",
        "axolotl": "sequence_len",
        "unsloth": "max_seq_length",
        "llama_factory": "cutoff_len",
    },
    "lora_r": {
        "trl": "r",
        "axolotl": "lora_r",
        "unsloth": "r",
        "llama_factory": "lora_rank",
    },
    "lora_alpha": {
        "trl": "lora_alpha",
        "axolotl": "lora_alpha",
        "unsloth": "lora_alpha",
        "llama_factory": "lora_alpha",
    },
    "lora_dropout": {
        "trl": "lora_dropout",
        "axolotl": "lora_dropout",
        "unsloth": "lora_dropout",
        "llama_factory": "lora_dropout",
    },
    "optimizer": {
        "trl": "optim",
        "axolotl": "optimizer",
        "unsloth": "optim",
        "llama_factory": "optim",
    },
    "lr_scheduler": {
        "trl": "lr_scheduler_type",
        "axolotl": "lr_scheduler",
        "unsloth": "lr_scheduler_type",
        "llama_factory": "lr_scheduler_type",
    },
}

# Parameter bounds for validation
PARAM_BOUNDS: dict[str, dict] = {
    "learning_rate": {"min": 1e-7, "max": 1e-1, "type": "float"},
    "num_epochs": {"min": 1, "max": 100, "type": "int"},
    "batch_size": {"min": 1, "max": 256, "type": "int"},
    "gradient_accumulation": {"min": 1, "max": 128, "type": "int"},
    "warmup_steps": {"min": 0, "max": 10000, "type": "int"},
    "warmup_ratio": {"min": 0.0, "max": 0.5, "type": "float"},
    "weight_decay": {"min": 0.0, "max": 1.0, "type": "float"},
    "max_seq_length": {"min": 64, "max": 131072, "type": "int"},
    "lora_r": {"min": 1, "max": 256, "type": "int"},
    "lora_alpha": {"min": 1, "max": 512, "type": "int"},
    "lora_dropout": {"min": 0.0, "max": 0.5, "type": "float"},
}


def to_framework(canonical: dict, framework: str) -> dict:
    """Convert canonical parameter names to framework-specific names."""
    result = {}
    for key, value in canonical.items():
        if key in PARAM_MAP and framework in PARAM_MAP[key]:
            result[PARAM_MAP[key][framework]] = value
        else:
            result[key] = value
    return result


def to_canonical(framework_config: dict, framework: str) -> dict:
    """Convert framework-specific parameter names to canonical names."""
    # Build reverse mapping for this framework
    reverse = {}
    for canonical_name, fw_map in PARAM_MAP.items():
        if framework in fw_map:
            reverse[fw_map[framework]] = canonical_name

    result = {}
    for key, value in framework_config.items():
        if key in reverse:
            result[reverse[key]] = value
        else:
            result[key] = value
    return result


def validate_params(canonical: dict) -> list[str]:
    """Validate parameter values against known bounds."""
    errors = []
    for key, value in canonical.items():
        if key in PARAM_BOUNDS:
            bounds = PARAM_BOUNDS[key]
            if value < bounds["min"]:
                errors.append(f"{key}={value} below minimum {bounds['min']}")
            if value > bounds["max"]:
                errors.append(f"{key}={value} above maximum {bounds['max']}")
    return errors


def get_searchable_params(framework: str) -> list[str]:
    """Get list of canonical parameter names searchable for a framework."""
    return [name for name, fw_map in PARAM_MAP.items() if framework in fw_map]
