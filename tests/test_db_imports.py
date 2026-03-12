"""Test that DB models can be imported (coverage for models.py)."""
import pytest


class TestDBImports:
    def test_import_models(self):
        from nightrun.db.models import (
            EvalDataset, Session, ExperimentNode, AuditLog, BillingRecord,
            SessionStatus, NodeStatus
        )
        assert SessionStatus.PENDING == "pending"
        assert SessionStatus.RUNNING == "running"
        assert SessionStatus.COMPLETED == "completed"
        assert SessionStatus.FAILED == "failed"
        assert SessionStatus.CANCELLED == "cancelled"
        assert NodeStatus.PENDING == "pending"
        assert NodeStatus.TRAINING == "training"
        assert NodeStatus.EVALUATING == "evaluating"
        assert NodeStatus.COMPLETED == "completed"
        assert NodeStatus.FAILED == "failed"
        assert NodeStatus.PRUNED == "pruned"

    def test_model_tablenames(self):
        from nightrun.db.models import EvalDataset, Session, ExperimentNode, AuditLog, BillingRecord
        assert EvalDataset.__tablename__ == "eval_datasets"
        assert Session.__tablename__ == "sessions"
        assert ExperimentNode.__tablename__ == "experiment_nodes"
        assert AuditLog.__tablename__ == "audit_logs"
        assert BillingRecord.__tablename__ == "billing_records"

    def test_import_session(self):
        from nightrun.db.session import Base, get_engine, get_session_factory
        assert Base is not None
        # Don't actually create engine/session (needs DB)


class TestSpecEngineExtended:
    def test_to_framework_config(self):
        from nightrun.spec.engine import ExperimentSpec
        spec = ExperimentSpec(
            framework="axolotl",
            base_model="test",
            dataset_path="/data",
            config={"learning_rate": 1e-4, "batch_size": 4},
        )
        fw_config = spec.to_framework_config()
        assert fw_config["micro_batch_size"] == 4

    def test_parse_trl_config(self):
        from nightrun.spec.engine import parse_trl_config
        content = "config = SFTConfig(learning_rate=1e-4, num_train_epochs=3)\n"
        result = parse_trl_config(content)
        assert "learning_rate" in result
