import pytest
from nightrun.eval.stats import welch_t_test, bh_fdr_correction, bootstrap_ci


class TestWelchTTest:
    def test_identical_groups(self):
        a = [1.0, 1.0, 1.0, 1.0]
        b = [1.0, 1.0, 1.0, 1.0]
        result = welch_t_test(a, b)
        assert result.p_value >= 0.9
        assert not result.significant

    def test_different_groups(self):
        a = [1.0, 1.1, 1.0, 1.1, 1.0]
        b = [5.0, 5.1, 5.0, 5.1, 5.0]
        result = welch_t_test(a, b)
        assert result.p_value < 0.05
        assert result.significant
        assert result.effect_size > 0

    def test_insufficient_data(self):
        result = welch_t_test([1.0], [2.0])
        assert result.p_value == 1.0
        assert result.method == "insufficient_data"


class TestBHFDR:
    def test_no_significant(self):
        p_values = [0.5, 0.6, 0.7, 0.8]
        result = bh_fdr_correction(p_values)
        assert not any(result)

    def test_all_significant(self):
        p_values = [0.001, 0.002, 0.003]
        result = bh_fdr_correction(p_values)
        assert all(result)

    def test_empty(self):
        assert bh_fdr_correction([]) == []


class TestBootstrapCI:
    def test_constant_values(self):
        values = [5.0] * 100
        lo, hi = bootstrap_ci(values)
        assert abs(lo - 5.0) < 0.01
        assert abs(hi - 5.0) < 0.01

    def test_ci_contains_mean(self):
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        lo, hi = bootstrap_ci(values)
        mean = sum(values) / len(values)
        assert lo <= mean <= hi

    def test_empty(self):
        lo, hi = bootstrap_ci([])
        assert lo == 0.0 and hi == 0.0
