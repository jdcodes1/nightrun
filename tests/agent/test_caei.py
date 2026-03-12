import pytest
from nightrun.agent.caei import compute_caei, CAEIInput, rank_nodes


class TestCAEI:
    def test_perfect_experiment(self):
        inp = CAEIInput(
            metric_delta=0.1, p_value=0.001, gpu_hours=0.5,
            novelty_score=0.9, depth=0, parent_metric=0.5
        )
        score = compute_caei(inp)
        assert 0.5 < score <= 1.0

    def test_zero_improvement(self):
        inp = CAEIInput(
            metric_delta=0.0, p_value=0.5, gpu_hours=1.0,
            novelty_score=0.5, depth=0
        )
        score = compute_caei(inp)
        assert 0.0 < score < 1.0

    def test_depth_discount(self):
        base = CAEIInput(metric_delta=0.1, p_value=0.01, gpu_hours=1.0, novelty_score=0.5, depth=0, parent_metric=0.5)
        deep = CAEIInput(metric_delta=0.1, p_value=0.01, gpu_hours=1.0, novelty_score=0.5, depth=5, parent_metric=0.5)
        assert compute_caei(base) > compute_caei(deep)

    def test_high_gpu_penalty(self):
        cheap = CAEIInput(metric_delta=0.1, p_value=0.01, gpu_hours=0.1, novelty_score=0.5, depth=0, parent_metric=0.5)
        expensive = CAEIInput(metric_delta=0.1, p_value=0.01, gpu_hours=100.0, novelty_score=0.5, depth=0, parent_metric=0.5)
        assert compute_caei(cheap) > compute_caei(expensive)

    def test_rank_nodes(self):
        nodes = [
            {"metric_delta": 0.01, "p_value": 0.5, "gpu_hours": 5, "novelty_score": 0.3, "depth": 2},
            {"metric_delta": 0.1, "p_value": 0.001, "gpu_hours": 0.5, "novelty_score": 0.9, "depth": 0},
        ]
        ranked = rank_nodes(nodes)
        assert ranked[0]["caei_score"] > ranked[1]["caei_score"]

    def test_score_bounds(self):
        inp = CAEIInput(metric_delta=100, p_value=0.0, gpu_hours=0.001, novelty_score=1.0, depth=0, parent_metric=0.01)
        score = compute_caei(inp)
        assert 0.0 <= score <= 1.0
