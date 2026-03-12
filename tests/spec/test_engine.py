import pytest
from nightrun.spec.engine import SpecEngine, ExperimentSpec, parse_axolotl_yaml


class TestSpecEngine:
    def setup_method(self):
        self.engine = SpecEngine()

    def test_valid_spec(self):
        spec = {
            "framework": "trl",
            "base_model": "meta-llama/Llama-3-8B",
            "dataset_path": "/data/train.jsonl",
            "config": {"learning_rate": 1e-4},
        }
        result = self.engine.validate(spec)
        assert result.valid

    def test_missing_framework(self):
        spec = {"base_model": "x", "dataset_path": "/data"}
        result = self.engine.validate(spec)
        assert not result.valid

    def test_invalid_framework(self):
        spec = {"framework": "invalid", "base_model": "x", "dataset_path": "/data"}
        result = self.engine.validate(spec)
        assert not result.valid

    def test_build_spec(self):
        raw = {
            "framework": "trl",
            "base_model": "meta-llama/Llama-3-8B",
            "dataset_path": "/data/train.jsonl",
            "config": {"learning_rate": 1e-4},
            "seeds": [42, 43],
        }
        spec = self.engine.build_spec(raw)
        assert spec.framework == "trl"
        assert spec.seeds == [42, 43]

    def test_apply_patch(self):
        raw = {
            "framework": "trl",
            "base_model": "x",
            "dataset_path": "/data",
            "config": {"learning_rate": 1e-4},
        }
        spec = self.engine.build_spec(raw)
        patched = self.engine.apply_patch(spec, {"learning_rate": 2e-4})
        assert patched.config["learning_rate"] == 2e-4

    def test_invalid_build_raises(self):
        with pytest.raises(ValueError):
            self.engine.build_spec({"framework": "invalid"})


class TestParseAxolotlYAML:
    def test_basic(self):
        content = """
learning_rate: 0.0001
num_epochs: 3
micro_batch_size: 4
sequence_len: 2048
"""
        result = parse_axolotl_yaml(content)
        assert result["learning_rate"] == 0.0001
        assert result["num_epochs"] == 3
        assert result["batch_size"] == 4
        assert result["max_seq_length"] == 2048
