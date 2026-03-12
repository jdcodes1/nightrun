import pytest
from nightrun.spec.config_extractor import (
    extract_from_yaml, extract_from_json, extract_from_python, merge_configs
)


class TestExtractYAML:
    def test_basic_yaml(self):
        content = "learning_rate: 0.001\nepochs: 3\n"
        result = extract_from_yaml(content)
        assert result["learning_rate"] == 0.001

    def test_invalid_yaml(self):
        assert extract_from_yaml("{invalid: [}") == {}


class TestExtractJSON:
    def test_basic_json(self):
        content = '{"lr": 0.001, "epochs": 3}'
        result = extract_from_json(content)
        assert result["lr"] == 0.001

    def test_invalid_json(self):
        assert extract_from_json("not json") == {}


class TestExtractPython:
    def test_sft_config(self):
        content = '''
config = SFTConfig(
    learning_rate=1e-4,
    num_train_epochs=3,
    per_device_train_batch_size=4,
)'''
        result = extract_from_python(content)
        assert result["learning_rate"] == 1e-4
        assert result["num_train_epochs"] == 3

    def test_no_config(self):
        assert extract_from_python("x = 5") == {}


class TestMergeConfigs:
    def test_simple_merge(self):
        base = {"a": 1, "b": 2}
        patch = {"b": 3, "c": 4}
        result = merge_configs(base, patch)
        assert result == {"a": 1, "b": 3, "c": 4}

    def test_nested_merge(self):
        base = {"a": {"x": 1, "y": 2}}
        patch = {"a": {"y": 3}}
        result = merge_configs(base, patch)
        assert result == {"a": {"x": 1, "y": 3}}
