"""Cross-customer signals - aggregated insights with k-anonymity.

Provides anonymized experiment insights across customers
while maintaining privacy through k-anonymity.
"""
from dataclasses import dataclass, field
from typing import Optional
from collections import defaultdict
import hashlib


@dataclass
class AggregatedSignal:
    """An anonymized signal aggregated across customers."""
    parameter: str
    value_range: tuple[float, float]
    avg_improvement: float
    num_observations: int  # must be >= k for anonymity
    framework: str
    model_family: str


class CrossCustomerAggregator:
    """Aggregates experiment signals across customers with k-anonymity."""

    def __init__(self, k: int = 5):
        self.k = k  # minimum observations for anonymity
        self._observations: dict[str, list[dict]] = defaultdict(list)

    def record_observation(self, customer_hash: str, framework: str,
                          model_family: str, parameter: str,
                          value: float, improvement: float) -> None:
        """Record an experiment observation."""
        key = f"{framework}:{model_family}:{parameter}"
        self._observations[key].append({
            "customer_hash": customer_hash,
            "value": value,
            "improvement": improvement,
        })

    def get_signals(self, framework: str, model_family: str) -> list[AggregatedSignal]:
        """Get aggregated signals for a framework/model combination."""
        signals = []
        prefix = f"{framework}:{model_family}:"

        for key, observations in self._observations.items():
            if not key.startswith(prefix):
                continue

            # Check k-anonymity: need >= k unique customers
            unique_customers = len(set(o["customer_hash"] for o in observations))
            if unique_customers < self.k:
                continue

            parameter = key.split(":")[-1]
            values = [o["value"] for o in observations]
            improvements = [o["improvement"] for o in observations]

            signals.append(AggregatedSignal(
                parameter=parameter,
                value_range=(min(values), max(values)),
                avg_improvement=sum(improvements) / len(improvements),
                num_observations=len(observations),
                framework=framework,
                model_family=model_family,
            ))

        return sorted(signals, key=lambda s: s.avg_improvement, reverse=True)

    def anonymize_customer_id(self, customer_id: str) -> str:
        """Hash customer ID for anonymity."""
        return hashlib.sha256(customer_id.encode()).hexdigest()[:16]

    def summary(self) -> dict:
        return {
            "total_keys": len(self._observations),
            "total_observations": sum(len(v) for v in self._observations.values()),
            "k_anonymity": self.k,
        }
