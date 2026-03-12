"""MLflow export - experiment logging and model registry.

Exports experiment results to MLflow for tracking,
model versioning, and deployment.
"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class MLflowConfig:
    tracking_uri: str = "http://localhost:5000"
    experiment_name: str = "nightrun"


class MLflowExporter:
    """Exports experiment data to MLflow."""

    def __init__(self, config: Optional[MLflowConfig] = None):
        self.config = config or MLflowConfig()
        self._initialized = False

    def log_experiment(self, node_id: str, metrics: dict, params: dict,
                       hypothesis: str = "", tags: Optional[dict] = None) -> dict:
        """Log an experiment run to MLflow."""
        try:
            import mlflow

            if not self._initialized:
                mlflow.set_tracking_uri(self.config.tracking_uri)
                mlflow.set_experiment(self.config.experiment_name)
                self._initialized = True

            with mlflow.start_run(run_name=f"nightrun-{node_id[:8]}"):
                mlflow.log_params(params)
                mlflow.log_metrics(metrics)
                mlflow.set_tag("hypothesis", hypothesis)
                mlflow.set_tag("node_id", node_id)
                if tags:
                    for k, v in tags.items():
                        mlflow.set_tag(k, str(v))

                run = mlflow.active_run()
                return {"status": "logged", "run_id": run.info.run_id}
        except ImportError:
            return {"status": "skipped", "reason": "mlflow not installed"}
        except Exception as e:
            return {"status": "error", "reason": str(e)}

    def register_model(self, model_path: str, model_name: str, node_id: str) -> dict:
        """Register a model in MLflow Model Registry."""
        try:
            import mlflow
            result = mlflow.register_model(
                f"runs:/{node_id}/{model_path}",
                model_name,
            )
            return {"status": "registered", "version": result.version}
        except ImportError:
            return {"status": "skipped", "reason": "mlflow not installed"}
        except Exception as e:
            return {"status": "error", "reason": str(e)}

    def export_session(self, session_id: str, results: list[dict]) -> list[dict]:
        """Export all results from a session."""
        exports = []
        for r in results:
            status = self.log_experiment(
                node_id=r.get("node_id", ""),
                metrics=r.get("metrics", {}),
                params=r.get("config", {}),
                hypothesis=r.get("hypothesis", ""),
            )
            exports.append(status)
        return exports
