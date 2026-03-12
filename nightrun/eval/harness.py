"""Evaluation harness for running and scoring experiments.

Supports multiple frameworks (Axolotl, trl, Unsloth, LLaMA-Factory)
with pluggable metric computation.
"""
import json
import time
import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Any
from pathlib import Path


@dataclass
class EvalResult:
    """Result from a single evaluation run."""
    metric_name: str
    metric_value: float
    all_metrics: dict[str, float] = field(default_factory=dict)
    seed: int = 42
    duration_seconds: float = 0.0
    predictions: list[dict] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class HarnessConfig:
    """Configuration for the eval harness."""
    dataset_path: str
    metric_name: str = "accuracy"
    num_samples: Optional[int] = None
    seeds: list[int] = field(default_factory=lambda: [42])
    timeout_seconds: int = 3600
    batch_size: int = 8
    framework: str = "trl"
    model_path: Optional[str] = None
    config_overrides: dict = field(default_factory=dict)


class BaseHarness(ABC):
    """Abstract base for evaluation harnesses."""

    def __init__(self, config: HarnessConfig):
        self.config = config

    @abstractmethod
    async def run(self) -> list[EvalResult]:
        """Run evaluation and return results per seed."""
        ...

    @abstractmethod
    def validate_config(self) -> list[str]:
        """Validate harness config, return list of errors."""
        ...


class DryRunHarness(BaseHarness):
    """Harness that simulates evaluation for testing."""

    def __init__(self, config: HarnessConfig, mock_results: Optional[dict] = None):
        super().__init__(config)
        self.mock_results = mock_results or {}

    async def run(self) -> list[EvalResult]:
        results = []
        for seed in self.config.seeds:
            import random
            rng = random.Random(seed)
            base_value = self.mock_results.get(self.config.metric_name, 0.75)
            noise = rng.gauss(0, 0.02)

            results.append(EvalResult(
                metric_name=self.config.metric_name,
                metric_value=round(base_value + noise, 4),
                all_metrics={
                    self.config.metric_name: round(base_value + noise, 4),
                    "loss": round(rng.uniform(0.3, 0.8), 4),
                },
                seed=seed,
                duration_seconds=rng.uniform(0.1, 1.0),
            ))
        return results

    def validate_config(self) -> list[str]:
        errors = []
        if not self.config.dataset_path:
            errors.append("dataset_path is required")
        return errors


class TRLHarness(BaseHarness):
    """Harness for trl/SFTTrainer-based training + eval."""

    async def run(self) -> list[EvalResult]:
        # In production, this would:
        # 1. Load the dataset
        # 2. Configure SFTTrainer with config overrides
        # 3. Train the model
        # 4. Run evaluation on eval split
        # 5. Compute metrics
        raise NotImplementedError("TRL harness requires GPU environment")

    def validate_config(self) -> list[str]:
        errors = []
        if not self.config.dataset_path:
            errors.append("dataset_path is required")
        if not self.config.model_path:
            errors.append("model_path is required for TRL harness")
        return errors


class AxolotlHarness(BaseHarness):
    """Harness for Axolotl YAML-based training + eval."""

    async def run(self) -> list[EvalResult]:
        raise NotImplementedError("Axolotl harness requires GPU environment")

    def validate_config(self) -> list[str]:
        errors = []
        if not self.config.dataset_path:
            errors.append("dataset_path is required")
        return errors


class UnslothHarness(BaseHarness):
    """Harness for Unsloth-accelerated training. Inherits TRL patterns."""

    async def run(self) -> list[EvalResult]:
        raise NotImplementedError("Unsloth harness requires GPU environment")

    def validate_config(self) -> list[str]:
        errors = []
        if not self.config.dataset_path:
            errors.append("dataset_path is required")
        if not self.config.model_path:
            errors.append("model_path is required for Unsloth harness")
        return errors


class LLaMAFactoryHarness(BaseHarness):
    """Harness for LLaMA-Factory training + eval."""

    async def run(self) -> list[EvalResult]:
        raise NotImplementedError("LLaMA-Factory harness requires GPU environment")

    def validate_config(self) -> list[str]:
        errors = []
        if not self.config.dataset_path:
            errors.append("dataset_path is required")
        return errors


def get_harness(config: HarnessConfig, dry_run: bool = False) -> BaseHarness:
    """Factory function to get the appropriate harness."""
    if dry_run:
        return DryRunHarness(config)

    harnesses = {
        "trl": TRLHarness,
        "axolotl": AxolotlHarness,
        "unsloth": UnslothHarness,
        "llama_factory": LLaMAFactoryHarness,
    }

    harness_cls = harnesses.get(config.framework)
    if not harness_cls:
        raise ValueError(f"Unknown framework: {config.framework}")
    return harness_cls(config)


class HarnessRunner:
    """Orchestrates multi-seed evaluation runs."""

    def __init__(self, harness: BaseHarness):
        self.harness = harness

    async def run_multi_seed(self) -> dict:
        """Run evaluation across all configured seeds."""
        results = await self.harness.run()

        if not results:
            return {"error": "No results produced"}

        values = [r.metric_value for r in results]
        mean_val = sum(values) / len(values)

        return {
            "metric_name": results[0].metric_name,
            "mean_value": round(mean_val, 4),
            "per_seed": [
                {"seed": r.seed, "value": r.metric_value, "duration": r.duration_seconds}
                for r in results
            ],
            "all_metrics": results[0].all_metrics,
            "num_seeds": len(results),
        }
