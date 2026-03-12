import pytest
from nightrun.eval.determinism import check_determinism, config_hash


class TestDeterminism:
    def test_identical(self):
        a = [0.85, 0.86, 0.84]
        b = [0.85, 0.86, 0.84]
        result = check_determinism(a, b)
        assert result.is_deterministic
        assert result.max_deviation == 0.0

    def test_small_deviation(self):
        a = [0.85, 0.86, 0.84]
        b = [0.85, 0.86, 0.8400001]
        result = check_determinism(a, b)
        assert result.is_deterministic

    def test_large_deviation(self):
        a = [0.85, 0.86, 0.84]
        b = [0.85, 0.86, 0.90]
        result = check_determinism(a, b)
        assert not result.is_deterministic

    def test_length_mismatch(self):
        result = check_determinism([1.0, 2.0], [1.0])
        assert not result.is_deterministic


class TestConfigHash:
    def test_deterministic(self):
        c1 = {"lr": 0.001, "epochs": 3}
        c2 = {"epochs": 3, "lr": 0.001}
        assert config_hash(c1) == config_hash(c2)

    def test_different_configs(self):
        c1 = {"lr": 0.001}
        c2 = {"lr": 0.01}
        assert config_hash(c1) != config_hash(c2)
