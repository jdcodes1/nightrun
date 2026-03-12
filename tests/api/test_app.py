import pytest
from httpx import AsyncClient, ASGITransport
from nightrun.api.app import app


@pytest.fixture
def client():
    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://test")


class TestHealth:
    @pytest.mark.asyncio
    async def test_health(self, client):
        resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "healthy"


class TestSessions:
    @pytest.mark.asyncio
    async def test_create_session(self, client):
        resp = await client.post("/sessions", json={
            "framework": "trl",
            "base_model": "test-model",
            "dataset_path": "/tmp/test.jsonl",
            "dry_run": True,
        })
        assert resp.status_code == 200
        assert "session_id" in resp.json()

    @pytest.mark.asyncio
    async def test_create_invalid_session(self, client):
        resp = await client.post("/sessions", json={
            "framework": "invalid",
            "base_model": "test",
            "dataset_path": "/tmp/test.jsonl",
        })
        assert resp.status_code == 400

    @pytest.mark.asyncio
    async def test_get_session(self, client):
        # Create first
        create_resp = await client.post("/sessions", json={
            "framework": "trl",
            "base_model": "test-model",
            "dataset_path": "/tmp/test.jsonl",
        })
        session_id = create_resp.json()["session_id"]

        resp = await client.get(f"/sessions/{session_id}")
        assert resp.status_code == 200
        assert resp.json()["status"] == "pending"

    @pytest.mark.asyncio
    async def test_get_nonexistent_session(self, client):
        resp = await client.get("/sessions/nonexistent")
        assert resp.status_code == 404


class TestConversations:
    @pytest.mark.asyncio
    async def test_send_message(self, client):
        resp = await client.post("/conversations/test-session/message", json={
            "content": "Hello"
        })
        assert resp.status_code == 200
        assert "user_message" in resp.json()

    @pytest.mark.asyncio
    async def test_get_history(self, client):
        # Send a message first
        await client.post("/conversations/test-session2/message", json={
            "content": "Hello"
        })
        resp = await client.get("/conversations/test-session2/history")
        assert resp.status_code == 200
        assert len(resp.json()["messages"]) > 0
