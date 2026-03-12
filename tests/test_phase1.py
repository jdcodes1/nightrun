"""Phase 1 integration tests."""
import pytest
from nightrun.eval.context_window import TokenBudget, ContextWindowManager, ContextChunk
from nightrun.agent.byoc import BYOCManager
from nightrun.api.hf_datasets import compute_file_sha256, verify_sha256
import tempfile
import os


class TestContextWindowIntegration:
    def test_full_context_workflow(self):
        budget = TokenBudget(max_tokens=5000)
        mgr = ContextWindowManager(budget)

        mgr.reserve_system(500)

        mgr.add_chunk(ContextChunk(content="Experiment history...", source="notebook", priority=10))
        mgr.add_chunk(ContextChunk(content="Similar past hypotheses...", source="rag", priority=5))
        mgr.add_chunk(ContextChunk(content="Config documentation...", source="docs", priority=3))

        ctx = mgr.build_context()
        assert "Experiment history" in ctx

        summary = mgr.summary()
        assert summary["total_chunks"] == 3


class TestBYOCIntegration:
    def test_full_byoc_workflow(self):
        mgr = BYOCManager()

        agent = mgr.register_agent("my-gpu", "RTX4090", gpu_count=1, vram_gb=24)

        job = mgr.submit_job("session-1", "node-1", {
            "framework": "trl",
            "learning_rate": 1e-4,
        })

        dispatched = mgr.dispatch_next()
        assert dispatched is not None

        mgr.complete_job(job.id, {"accuracy": 0.92})

        status = mgr.get_queue_status()
        assert status["agents_idle"] == 1
        assert status["jobs_completed"] == 1


class TestHFDatasetVerification:
    def test_sha256_verification(self):
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.jsonl') as f:
            f.write('{"text": "hello"}\n')
            f.flush()
            sha = compute_file_sha256(f.name)
            assert verify_sha256(f.name, sha)
            assert not verify_sha256(f.name, "wrong_hash")
        os.unlink(f.name)
