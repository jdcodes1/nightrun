import pytest
from nightrun.spec.param_mapping import (
    to_framework, to_canonical, validate_params, get_searchable_params
)


class TestToFramework:
    def test_trl(self):
        canonical = {"learning_rate": 1e-4, "num_epochs": 3}
        result = to_framework(canonical, "trl")
        assert result["learning_rate"] == 1e-4
        assert result["num_train_epochs"] == 3

    def test_axolotl(self):
        canonical = {"batch_size": 4, "max_seq_length": 2048}
        result = to_framework(canonical, "axolotl")
        assert result["micro_batch_size"] == 4
        assert result["sequence_len"] == 2048

    def test_unknown_param_passthrough(self):
        canonical = {"custom_param": 42}
        result = to_framework(canonical, "trl")
        assert result["custom_param"] == 42


class TestToCanonical:
    def test_trl_to_canonical(self):
        fw = {"num_train_epochs": 3, "per_device_train_batch_size": 8}
        result = to_canonical(fw, "trl")
        assert result["num_epochs"] == 3
        assert result["batch_size"] == 8

    def test_axolotl_to_canonical(self):
        fw = {"micro_batch_size": 4, "sequence_len": 2048}
        result = to_canonical(fw, "axolotl")
        assert result["batch_size"] == 4
        assert result["max_seq_length"] == 2048


class TestValidateParams:
    def test_valid(self):
        assert validate_params({"learning_rate": 1e-4}) == []

    def test_out_of_range(self):
        errors = validate_params({"learning_rate": 10.0})
        assert len(errors) > 0

    def test_unknown_param_ignored(self):
        assert validate_params({"custom": 42}) == []


class TestGetSearchableParams:
    def test_trl_params(self):
        params = get_searchable_params("trl")
        assert "learning_rate" in params
        assert "lora_r" in params
