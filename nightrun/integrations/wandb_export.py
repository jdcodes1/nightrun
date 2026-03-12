"""WandB export - artifact upload and run logging.

Exports experiment results to Weights & Biases for
visualization and collaboration.
"""
from dataclasses import dataclass
from typing import Optional, Any


@dataclass
class WandbRunConfig:
    project: str = "nightrun"
    entity: Optional[str] = None
    tags: list[str] = None

    def __post_init__(self):
        if self.tags is None:
            self.tags = []


class WandbExporter:
    """Exports experiment data to Weights & Biases."""

    def __init__(self, api_key: str = "", config: Optional[WandbRunConfig] = None):
        self._api_key = api_key
        self.config = config or WandbRunConfig()
        self._initialized = False

    def log_experiment(self, node_id: str, metrics: dict, config: dict,
                       hypothesis: str = "", parent_id: Optional[str] = None) -> dict:
        """Log an experiment result to WandB."""
        run_data = {
            "node_id": node_id,
            "hypothesis": hypothesis,
            "parent_id": parent_id,
            "config": config,
            "metrics": metrics,
        }

        if not self._api_key:
            return {"status": "skipped", "reason": "no API key", "data": run_data}

        try:
            import wandb
            if not self._initialized:
                wandb.login(key=self._api_key)
                self._initialized = True

            run = wandb.init(
                project=self.config.project,
                entity=self.config.entity,
                name=f"exp-{node_id[:8]}",
                tags=self.config.tags + ["nightrun"],
                config=config,
                reinit=True,
            )
            wandb.log(metrics)
            wandb.summary["hypothesis"] = hypothesis
            if parent_id:
                wandb.summary["parent_id"] = parent_id
            wandb.finish()

            return {"status": "logged", "run_id": run.id, "url": run.url}
        except ImportError:
            return {"status": "skipped", "reason": "wandb not installed"}
        except Exception as e:
            return {"status": "error", "reason": str(e)}

    def upload_artifact(self, name: str, file_path: str, artifact_type: str = "model") -> dict:
        """Upload a file as a WandB artifact."""
        if not self._api_key:
            return {"status": "skipped", "reason": "no API key"}

        try:
            import wandb
            if not self._initialized:
                wandb.login(key=self._api_key)
                self._initialized = True

            run = wandb.init(project=self.config.project, reinit=True)
            artifact = wandb.Artifact(name, type=artifact_type)
            artifact.add_file(file_path)
            run.log_artifact(artifact)
            wandb.finish()

            return {"status": "uploaded", "artifact_name": name}
        except ImportError:
            return {"status": "skipped", "reason": "wandb not installed"}
        except Exception as e:
            return {"status": "error", "reason": str(e)}

    def export_session(self, session_id: str, results: list[dict]) -> list[dict]:
        """Export all results from a session to WandB."""
        exports = []
        for r in results:
            status = self.log_experiment(
                node_id=r.get("node_id", ""),
                metrics=r.get("metrics", {}),
                config=r.get("config", {}),
                hypothesis=r.get("hypothesis", ""),
                parent_id=r.get("parent_id"),
            )
            exports.append(status)
        return exports
