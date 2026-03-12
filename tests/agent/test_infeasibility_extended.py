"""Extended infeasibility tests."""
import pytest
from nightrun.agent.infeasibility import check_repeated_configs, check_budget


class TestRepeatedConfigs:
    def test_too_few_configs(self):
        result = check_repeated_configs([{"lr": 0.001}])
        assert not result.is_infeasible

    def test_different_configs(self):
        configs = [
            {"lr": 0.001},
            {"batch_size": 4},
            {"epochs": 3},
            {"weight_decay": 0.01},
            {"warmup": 100},
        ]
        result = check_repeated_configs(configs)
        assert not result.is_infeasible

    def test_repeated_same_keys(self):
        configs = [
            {"lr": 0.001},
            {"lr": 0.002},
            {"lr": 0.003},
            {"lr": 0.004},
            {"lr": 0.005},
        ]
        result = check_repeated_configs(configs)
        assert result.is_infeasible


class TestBudgetNearlyExhausted:
    def test_nearly_exhausted(self):
        result = check_budget(9.5, 10.0)
        assert result.is_infeasible
        assert "nearly" in result.reason.lower() or "exhausted" in result.reason.lower()
