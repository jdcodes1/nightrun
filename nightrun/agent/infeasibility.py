"""Infeasibility detection for experiment search.

Detects when further experimentation is unlikely to yield improvements:
- Metric plateau (variance below threshold)
- Budget exhaustion
- Search space exhaustion (repeated similar configs)
- LLM-declared infeasibility
"""
from typing import Optional
from dataclasses import dataclass


@dataclass
class InfeasibilityCheck:
    is_infeasible: bool
    reason: str
    confidence: float  # 0-1


def check_plateau(
    metric_values: list[float],
    window: int = 5,
    threshold: float = 0.001,
) -> InfeasibilityCheck:
    """Check if metrics have plateaued."""
    if len(metric_values) < window:
        return InfeasibilityCheck(False, "", 0.0)

    recent = metric_values[-window:]
    mean = sum(recent) / len(recent)
    variance = sum((x - mean) ** 2 for x in recent) / len(recent)

    if variance < threshold:
        return InfeasibilityCheck(
            True,
            f"Metric plateau detected: variance={variance:.6f} < {threshold}",
            min(1.0, 1.0 - variance / threshold)
        )
    return InfeasibilityCheck(False, "", 0.0)


def check_budget(
    gpu_hours_used: float,
    budget_gpu_hours: Optional[float],
) -> InfeasibilityCheck:
    """Check if GPU budget is exhausted."""
    if budget_gpu_hours is None:
        return InfeasibilityCheck(False, "", 0.0)

    if gpu_hours_used >= budget_gpu_hours:
        return InfeasibilityCheck(
            True,
            f"GPU budget exhausted: {gpu_hours_used:.1f}/{budget_gpu_hours:.1f} hours",
            1.0
        )

    remaining_fraction = 1.0 - (gpu_hours_used / budget_gpu_hours)
    if remaining_fraction < 0.1:
        return InfeasibilityCheck(
            True,
            f"GPU budget nearly exhausted: {remaining_fraction*100:.0f}% remaining",
            0.8
        )
    return InfeasibilityCheck(False, "", 0.0)


def check_depth(current_depth: int, max_depth: int) -> InfeasibilityCheck:
    """Check if max tree depth reached."""
    if current_depth >= max_depth:
        return InfeasibilityCheck(
            True,
            f"Max depth reached: {current_depth}/{max_depth}",
            1.0
        )
    return InfeasibilityCheck(False, "", 0.0)


def check_repeated_configs(
    config_patches: list[dict],
    similarity_threshold: float = 0.9,
) -> InfeasibilityCheck:
    """Check if configs are becoming repetitive."""
    if len(config_patches) < 3:
        return InfeasibilityCheck(False, "", 0.0)

    recent = config_patches[-5:]
    key_sets = [set(c.keys()) for c in recent]

    # Check if recent configs modify the same keys
    if len(key_sets) >= 3:
        common = key_sets[0]
        for ks in key_sets[1:]:
            common = common & ks
        overlap = len(common) / max(len(key_sets[0]), 1)
        if overlap >= similarity_threshold:
            return InfeasibilityCheck(
                True,
                f"Repeated config pattern detected: {overlap:.0%} key overlap",
                overlap
            )
    return InfeasibilityCheck(False, "", 0.0)


def run_all_checks(
    metric_values: list[float],
    gpu_hours_used: float,
    budget_gpu_hours: Optional[float],
    current_depth: int,
    max_depth: int,
    config_patches: list[dict],
    llm_infeasible_reason: Optional[str] = None,
) -> Optional[InfeasibilityCheck]:
    """Run all infeasibility checks. Return first failure or None."""
    if llm_infeasible_reason:
        return InfeasibilityCheck(True, f"LLM declared: {llm_infeasible_reason}", 0.9)

    checks = [
        check_depth(current_depth, max_depth),
        check_budget(gpu_hours_used, budget_gpu_hours),
        check_plateau(metric_values),
        check_repeated_configs(config_patches),
    ]

    for check in checks:
        if check.is_infeasible:
            return check
    return None
