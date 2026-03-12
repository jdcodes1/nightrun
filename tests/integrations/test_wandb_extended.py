"""Extended WandB export tests."""
import pytest
from nightrun.integrations.wandb_export import WandbExporter, WandbRunConfig


class TestWandbExporterExtended:
    def test_upload_artifact_no_key(self):
        exporter = WandbExporter()
        result = exporter.upload_artifact("model", "/tmp/model.bin")
        assert result["status"] == "skipped"

    def test_custom_config(self):
        config = WandbRunConfig(project="my-project", entity="my-team", tags=["test"])
        exporter = WandbExporter(config=config)
        assert exporter.config.project == "my-project"
        assert exporter.config.entity == "my-team"

    def test_log_with_parent_id(self):
        exporter = WandbExporter()
        result = exporter.log_experiment("n1", {"acc": 0.9}, {"lr": 1e-4}, parent_id="p1")
        assert result["status"] == "skipped"
        assert result["data"]["parent_id"] == "p1"

    def test_export_empty_session(self):
        exporter = WandbExporter()
        result = exporter.export_session("s1", [])
        assert result == []
