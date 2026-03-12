"""Determinism validation for evaluation runs.

Ensures that evaluation results are reproducible across
identical seeds and configurations.
"""
import hashlib
import json
from dataclasses import dataclass


@dataclass
class DeterminismResult:
    is_deterministic: bool
    max_deviation: float
    details: str


def check_determinism(
    results_a: list[float],
    results_b: list[float],
    tolerance: float = 1e-6,
) -> DeterminismResult:
    """Check if two runs with same seeds produce same results.

    Args:
        results_a: Metric values from first run
        results_b: Metric values from second run (same seeds)
        tolerance: Maximum allowed deviation
    """
    if len(results_a) != len(results_b):
        return DeterminismResult(
            is_deterministic=False,
            max_deviation=float('inf'),
            details=f"Length mismatch: {len(results_a)} vs {len(results_b)}"
        )

    if not results_a:
        return DeterminismResult(True, 0.0, "Empty results")

    deviations = [abs(a - b) for a, b in zip(results_a, results_b)]
    max_dev = max(deviations)

    return DeterminismResult(
        is_deterministic=max_dev <= tolerance,
        max_deviation=max_dev,
        details=f"Max deviation: {max_dev:.2e} (tolerance: {tolerance:.2e})"
    )


def config_hash(config: dict) -> str:
    """Compute deterministic hash of a configuration."""
    canonical = json.dumps(config, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]
