"""Extended API tests for uncovered routes."""
import pytest
import io
from httpx import AsyncClient, ASGITransport
from nightrun.api.app import app, sessions, runners


@pytest.fixture
def client():
    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://test")


class TestStartSession:
    @pytest.mark.asyncio
    async def test_start_nonexistent(self, client):
        resp = await client.post("/sessions/nonexistent/start")
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_start_already_running(self, client):
        from nightrun.api.app import sessions as app_sessions
        # Create session
        resp = await client.post("/sessions", json={
            "framework": "trl", "base_model": "test", "dataset_path": "/tmp/t", "dry_run": True,
        })
        sid = resp.json()["session_id"]
        # Force status to running to test the guard
        app_sessions[sid]["status"] = "running"
        resp2 = await client.post(f"/sessions/{sid}/start")
        assert resp2.status_code == 400


class TestStopSession:
    @pytest.mark.asyncio
    async def test_stop_nonexistent(self, client):
        resp = await client.post("/sessions/nonexistent/stop")
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_stop_running(self, client):
        resp = await client.post("/sessions", json={
            "framework": "trl", "base_model": "test", "dataset_path": "/tmp/t", "dry_run": True,
        })
        sid = resp.json()["session_id"]
        await client.post(f"/sessions/{sid}/start")
        resp2 = await client.post(f"/sessions/{sid}/stop")
        assert resp2.status_code == 200
        assert resp2.json()["status"] == "cancelled"


class TestGetTree:
    @pytest.mark.asyncio
    async def test_tree_nonexistent(self, client):
        resp = await client.get("/sessions/nonexistent/tree")
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_tree_empty(self, client):
        resp = await client.post("/sessions", json={
            "framework": "trl", "base_model": "test", "dataset_path": "/tmp/t",
        })
        sid = resp.json()["session_id"]
        resp2 = await client.get(f"/sessions/{sid}/tree")
        assert resp2.status_code == 200
        assert resp2.json()["total_nodes"] == 0


class TestDatasetUpload:
    @pytest.mark.asyncio
    async def test_upload_jsonl(self, client):
        content = b'{"text": "hello"}\n{"text": "world"}\n'
        resp = await client.post(
            "/datasets",
            files={"file": ("test.jsonl", io.BytesIO(content), "application/jsonl")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["format"] == "jsonl"
        assert data["row_count"] == 2
        assert len(data["sha256"]) == 64


class TestConversationHistory:
    @pytest.mark.asyncio
    async def test_history_nonexistent(self, client):
        resp = await client.get("/conversations/nonexistent-conv/history")
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_send_and_get_history(self, client):
        sid = "conv-test-123"
        await client.post(f"/conversations/{sid}/message", json={"content": "Hello"})
        await client.post(f"/conversations/{sid}/message", json={"content": "Set framework to trl"})
        resp = await client.get(f"/conversations/{sid}/history")
        assert resp.status_code == 200
        msgs = resp.json()["messages"]
        assert len(msgs) >= 2
