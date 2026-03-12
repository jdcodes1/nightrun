import pytest
from nightrun.agent.byoc import BYOCManager, AgentStatus


class TestBYOCManager:
    def test_register_agent(self):
        mgr = BYOCManager()
        agent = mgr.register_agent("worker-1", "A100", gpu_count=1, vram_gb=80)
        assert agent.name == "worker-1"
        assert agent.status == AgentStatus.IDLE

    def test_submit_and_dispatch(self):
        mgr = BYOCManager()
        mgr.register_agent("worker-1", "A100")
        job = mgr.submit_job("s1", "n1", {"lr": 0.001})
        result = mgr.dispatch_next()
        assert result is not None
        dispatched_job, agent = result
        assert agent.status == AgentStatus.BUSY
        assert dispatched_job.status == "running"

    def test_no_dispatch_when_no_agents(self):
        mgr = BYOCManager()
        mgr.submit_job("s1", "n1", {})
        assert mgr.dispatch_next() is None

    def test_complete_job(self):
        mgr = BYOCManager()
        mgr.register_agent("worker-1", "A100")
        job = mgr.submit_job("s1", "n1", {})
        mgr.dispatch_next()
        completed = mgr.complete_job(job.id, {"accuracy": 0.95})
        assert completed is not None

    def test_queue_status(self):
        mgr = BYOCManager()
        mgr.register_agent("w1", "A100")
        mgr.register_agent("w2", "A100")
        mgr.submit_job("s1", "n1", {})
        status = mgr.get_queue_status()
        assert status["agents_total"] == 2
        assert status["jobs_queued"] == 1

    def test_unregister(self):
        mgr = BYOCManager()
        agent = mgr.register_agent("w1", "A100")
        assert mgr.unregister_agent(agent.id)
        assert len(mgr.agents) == 0
