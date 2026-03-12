import pytest
from nightrun.agent.infeasibility import (
    check_plateau, check_budget, check_depth,
    check_repeated_configs, run_all_checks
)


class TestCheckPlateau:
    def test_no_plateau(self):
        values = [0.5, 0.6, 0.7, 0.8, 0.9]
        result = check_plateau(values)
        assert not result.is_infeasible

    def test_plateau_detected(self):
        values = [0.85, 0.85, 0.85, 0.85, 0.85]
        result = check_plateau(values)
        assert result.is_infeasible

    def test_too_few_values(self):
        result = check_plateau([0.5, 0.5])
        assert not result.is_infeasible


class TestCheckBudget:
    def test_within_budget(self):
        result = check_budget(5.0, 10.0)
        assert not result.is_infeasible

    def test_budget_exhausted(self):
        result = check_budget(10.0, 10.0)
        assert result.is_infeasible

    def test_no_budget(self):
        result = check_budget(100.0, None)
        assert not result.is_infeasible


class TestCheckDepth:
    def test_within_depth(self):
        result = check_depth(2, 5)
        assert not result.is_infeasible

    def test_max_depth(self):
        result = check_depth(5, 5)
        assert result.is_infeasible


class TestRunAllChecks:
    def test_all_clear(self):
        result = run_all_checks(
            metric_values=[0.5, 0.6, 0.7, 0.8, 0.9],
            gpu_hours_used=1.0, budget_gpu_hours=10.0,
            current_depth=1, max_depth=5,
            config_patches=[{"lr": 0.001}],
        )
        assert result is None

    def test_llm_infeasible(self):
        result = run_all_checks(
            metric_values=[], gpu_hours_used=0, budget_gpu_hours=None,
            current_depth=0, max_depth=5, config_patches=[],
            llm_infeasible_reason="Search space exhausted",
        )
        assert result is not None
        assert result.is_infeasible
