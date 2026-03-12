"""Config extractor - parses framework configuration files.

Extracts training configuration from:
- Axolotl YAML files
- trl Python configs
- Unsloth configs (trl-based)
- LLaMA-Factory YAML/JSON configs
"""
import json
import re
from typing import Any, Optional
from pathlib import Path


def extract_from_yaml(content: str) -> dict:
    """Extract config from YAML content."""
    import yaml
    try:
        return yaml.safe_load(content) or {}
    except yaml.YAMLError:
        return {}


def extract_from_json(content: str) -> dict:
    """Extract config from JSON content."""
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {}


def extract_from_python(content: str) -> dict:
    """Extract config dict from Python source code.

    Looks for common patterns like:
    - SFTConfig(...)
    - TrainingArguments(...)
    - dict assignments
    """
    config = {}

    # Match keyword arguments in constructor calls
    # e.g., SFTConfig(learning_rate=1e-4, num_train_epochs=3)
    patterns = [
        r'(?:SFTConfig|TrainingArguments|LoraConfig|BitsAndBytesConfig)\s*\((.*?)\)',
    ]

    for pattern in patterns:
        matches = re.findall(pattern, content, re.DOTALL)
        for match in matches:
            # Extract key=value pairs
            kv_pattern = r'(\w+)\s*=\s*([^,\)]+)'
            for key, value in re.findall(kv_pattern, match):
                config[key] = _parse_value(value.strip())

    return config


def _parse_value(value_str: str) -> Any:
    """Parse a Python value string to its Python type."""
    value_str = value_str.strip().rstrip(',')

    if value_str in ('True', 'true'):
        return True
    if value_str in ('False', 'false'):
        return False
    if value_str in ('None', 'null'):
        return None

    # Try int
    try:
        return int(value_str)
    except ValueError:
        pass

    # Try float (including scientific notation)
    try:
        return float(value_str)
    except ValueError:
        pass

    # String (strip quotes)
    if (value_str.startswith('"') and value_str.endswith('"')) or \
       (value_str.startswith("'") and value_str.endswith("'")):
        return value_str[1:-1]

    return value_str


def extract_config(file_path: str, content: Optional[str] = None) -> dict:
    """Extract config from a file, auto-detecting format."""
    path = Path(file_path)

    if content is None:
        content = path.read_text()

    suffix = path.suffix.lower()

    if suffix in ('.yml', '.yaml'):
        return extract_from_yaml(content)
    elif suffix == '.json':
        return extract_from_json(content)
    elif suffix == '.py':
        return extract_from_python(content)
    else:
        # Try JSON, then YAML
        result = extract_from_json(content)
        if result:
            return result
        return extract_from_yaml(content)


def merge_configs(base: dict, patch: dict) -> dict:
    """Deep merge patch into base config."""
    result = base.copy()
    for key, value in patch.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = value
    return result
