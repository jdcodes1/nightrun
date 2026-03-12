"""OptFormer - transfer learning for hyperparameter optimization.

Uses OptFormer-style transfer learning to warm-start
hyperparameter search based on prior experiments.
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class OptFormerConfig:
    """Configuration for OptFormer transfer learning."""
    embedding_dim: int = 64
    num_heads: int = 4
    num_layers: int = 2
    max_history: int = 100
    temperature: float = 1.0


@dataclass
class HyperparameterTrial:
    """A single hyperparameter trial for transfer learning."""
    params: dict
    metric_value: float
    framework: str = ""
    model_family: str = ""


class OptFormerPredictor:
    """Predicts promising hyperparameters using transfer learning.

    In production, this would use a transformer model trained on
    historical experiment data. This is a heuristic stub.
    """

    def __init__(self, config: Optional[OptFormerConfig] = None):
        self.config = config or OptFormerConfig()
        self._history: list[HyperparameterTrial] = []

    def add_trial(self, params: dict, metric_value: float,
                  framework: str = "", model_family: str = "") -> None:
        """Add a completed trial to history."""
        self._history.append(HyperparameterTrial(
            params=params,
            metric_value=metric_value,
            framework=framework,
            model_family=model_family,
        ))
        # Keep history bounded
        if len(self._history) > self.config.max_history:
            self._history = self._history[-self.config.max_history:]

    def suggest(self, framework: str = "", model_family: str = "",
                num_suggestions: int = 3) -> list[dict]:
        """Suggest promising hyperparameters based on history."""
        relevant = [t for t in self._history
                    if (not framework or t.framework == framework)
                    and (not model_family or t.model_family == model_family)]

        if not relevant:
            return self._default_suggestions(num_suggestions)

        # Sort by metric value descending, take top performers
        relevant.sort(key=lambda t: t.metric_value, reverse=True)
        top = relevant[:num_suggestions]

        suggestions = []
        for trial in top:
            # Perturb slightly for exploration
            suggestion = {}
            for key, value in trial.params.items():
                if isinstance(value, (int, float)):
                    import random
                    perturbation = random.gauss(0, 0.1)
                    suggestion[key] = value * (1 + perturbation)
                    if isinstance(value, int):
                        suggestion[key] = max(1, round(suggestion[key]))
                else:
                    suggestion[key] = value
            suggestions.append(suggestion)

        return suggestions

    def _default_suggestions(self, n: int) -> list[dict]:
        """Default suggestions when no history is available."""
        defaults = [
            {"learning_rate": 1e-4, "num_epochs": 3, "batch_size": 4},
            {"learning_rate": 5e-5, "num_epochs": 5, "batch_size": 8},
            {"learning_rate": 2e-4, "num_epochs": 2, "batch_size": 4, "weight_decay": 0.01},
        ]
        return defaults[:n]

    def get_statistics(self) -> dict:
        """Get statistics about the trial history."""
        if not self._history:
            return {"total_trials": 0}

        metrics = [t.metric_value for t in self._history]
        return {
            "total_trials": len(self._history),
            "best_metric": max(metrics),
            "worst_metric": min(metrics),
            "avg_metric": sum(metrics) / len(metrics),
            "frameworks": list(set(t.framework for t in self._history if t.framework)),
        }
