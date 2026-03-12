"""Lab Notebook - tracks experiment history and running statistics.

Uses Welford's online algorithm for numerically stable
incremental mean/variance computation.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional
import math
import json


@dataclass
class WelfordState:
    """Running statistics using Welford's online algorithm."""
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, value: float) -> None:
        """Add a new value and update running statistics."""
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    @property
    def variance(self) -> float:
        """Population variance."""
        if self.count < 2:
            return 0.0
        return self.m2 / self.count

    @property
    def sample_variance(self) -> float:
        """Sample variance (Bessel's correction)."""
        if self.count < 2:
            return 0.0
        return self.m2 / (self.count - 1)

    @property
    def std(self) -> float:
        """Population standard deviation."""
        return math.sqrt(self.variance)

    @property
    def sample_std(self) -> float:
        """Sample standard deviation."""
        return math.sqrt(self.sample_variance)


@dataclass
class NotebookEntry:
    """A single experiment entry in the lab notebook."""
    node_id: str
    hypothesis: str
    config_patch: dict
    metric_name: str
    metric_value: Optional[float] = None
    parent_id: Optional[str] = None
    depth: int = 0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    notes: str = ""
    tags: list[str] = field(default_factory=list)


class LabNotebook:
    """Maintains experiment history and running statistics per metric."""

    def __init__(self):
        self.entries: list[NotebookEntry] = []
        self._stats: dict[str, WelfordState] = {}  # metric_name -> WelfordState
        self._best: dict[str, tuple[float, str]] = {}  # metric_name -> (value, node_id)

    def record(self, entry: NotebookEntry) -> None:
        """Record a new experiment entry."""
        self.entries.append(entry)
        if entry.metric_value is not None:
            metric = entry.metric_name
            if metric not in self._stats:
                self._stats[metric] = WelfordState()
            self._stats[metric].update(entry.metric_value)

            # Track best
            if metric not in self._best or entry.metric_value > self._best[metric][0]:
                self._best[metric] = (entry.metric_value, entry.node_id)

    def get_stats(self, metric_name: str) -> Optional[WelfordState]:
        """Get running statistics for a metric."""
        return self._stats.get(metric_name)

    def get_best(self, metric_name: str) -> Optional[tuple[float, str]]:
        """Get best value and node_id for a metric."""
        return self._best.get(metric_name)

    def get_history(self, metric_name: Optional[str] = None) -> list[NotebookEntry]:
        """Get experiment history, optionally filtered by metric."""
        if metric_name is None:
            return list(self.entries)
        return [e for e in self.entries if e.metric_name == metric_name]

    def get_lineage(self, node_id: str) -> list[NotebookEntry]:
        """Get the ancestry chain for a node."""
        entries_by_id = {e.node_id: e for e in self.entries}
        lineage = []
        current = entries_by_id.get(node_id)
        while current:
            lineage.append(current)
            current = entries_by_id.get(current.parent_id) if current.parent_id else None
        lineage.reverse()
        return lineage

    def summary(self) -> dict:
        """Generate a summary of the notebook."""
        return {
            "total_experiments": len(self.entries),
            "metrics_tracked": list(self._stats.keys()),
            "best_values": {k: v[0] for k, v in self._best.items()},
            "stats": {
                k: {"mean": v.mean, "std": v.std, "count": v.count}
                for k, v in self._stats.items()
            },
        }

    def to_json(self) -> str:
        """Serialize notebook to JSON."""
        return json.dumps({
            "entries": [
                {
                    "node_id": e.node_id,
                    "hypothesis": e.hypothesis,
                    "config_patch": e.config_patch,
                    "metric_name": e.metric_name,
                    "metric_value": e.metric_value,
                    "parent_id": e.parent_id,
                    "depth": e.depth,
                    "timestamp": e.timestamp,
                    "notes": e.notes,
                    "tags": e.tags,
                }
                for e in self.entries
            ]
        }, indent=2)
