"""CAEI - Compound Autonomous Experiment Index.

Measures quality of an experiment node considering:
- metric improvement over parent
- statistical significance (p-value)
- resource efficiency (GPU hours)
- novelty of hypothesis
"""
import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class CAEIInput:
    metric_delta: float  # improvement over parent
    p_value: float  # statistical significance
    gpu_hours: float  # resource cost
    novelty_score: float  # 0-1, how novel the hypothesis is
    depth: int  # tree depth
    parent_metric: Optional[float] = None


def compute_caei(inp: CAEIInput) -> float:
    """Compute CAEI score for an experiment node.

    Formula: w1*improvement + w2*significance + w3*efficiency + w4*novelty
    with depth discount factor.
    """
    w_improve = 0.40
    w_signif = 0.25
    w_effic = 0.20
    w_novel = 0.15

    # Improvement component: normalized metric delta
    if inp.parent_metric and inp.parent_metric != 0:
        rel_improvement = inp.metric_delta / abs(inp.parent_metric)
    else:
        rel_improvement = inp.metric_delta
    improvement = _sigmoid(rel_improvement * 10)

    # Significance component: transform p-value
    if inp.p_value <= 0:
        significance = 1.0
    elif inp.p_value >= 1:
        significance = 0.0
    else:
        significance = 1.0 - inp.p_value

    # Efficiency component: penalize high GPU usage
    efficiency = 1.0 / (1.0 + inp.gpu_hours)

    # Novelty component
    novelty = max(0.0, min(1.0, inp.novelty_score))

    # Depth discount: deeper experiments get slight discount
    depth_discount = 0.95 ** inp.depth

    raw = (
        w_improve * improvement +
        w_signif * significance +
        w_effic * efficiency +
        w_novel * novelty
    )

    return round(raw * depth_discount, 4)


def _sigmoid(x: float) -> float:
    """Sigmoid function bounded [0, 1]."""
    return 1.0 / (1.0 + math.exp(-max(-500, min(500, x))))


def rank_nodes(nodes: list[dict]) -> list[dict]:
    """Rank experiment nodes by CAEI score descending."""
    scored = []
    for node in nodes:
        inp = CAEIInput(
            metric_delta=node.get("metric_delta", 0),
            p_value=node.get("p_value", 1.0),
            gpu_hours=node.get("gpu_hours", 1.0),
            novelty_score=node.get("novelty_score", 0.5),
            depth=node.get("depth", 0),
            parent_metric=node.get("parent_metric"),
        )
        node["caei_score"] = compute_caei(inp)
        scored.append(node)
    return sorted(scored, key=lambda n: n["caei_score"], reverse=True)
