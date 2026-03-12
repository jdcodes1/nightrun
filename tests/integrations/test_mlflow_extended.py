"""Extended MLflow export tests."""
import pytest
from nightrun.integrations.mlflow_export import MLflowExporter, MLflowConfig


class TestMLflowExporterExtended:
    def test_custom_config(self):
        config = MLflowConfig(tracking_uri="http://my-mlflow:5000", experiment_name="my-exp")
        exporter = MLflowExporter(config=config)
        assert exporter.config.tracking_uri == "http://my-mlflow:5000"

    def test_register_model_no_mlflow(self):
        exporter = MLflowExporter()
        result = exporter.register_model("/tmp/model", "my-model", "node-123")
        assert result["status"] in ("skipped", "error")

    def test_export_empty_session(self):
        exporter = MLflowExporter()
        result = exporter.export_session("s1", [])
        assert result == []
