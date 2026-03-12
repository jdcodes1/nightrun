"""FastAPI application - main API entry point.

Routes:
- POST /sessions — create experiment session
- GET /sessions/{id} — get session status
- POST /sessions/{id}/start — start experiment run
- POST /sessions/{id}/stop — stop experiment run
- GET /sessions/{id}/tree — get experiment tree
- POST /datasets — upload dataset
- POST /datasets/hf — download HuggingFace dataset
- POST /conversations/{id}/message — send message
- GET /conversations/{id}/history — get conversation history
- GET /health — health check
"""
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uuid
import asyncio

from nightrun.api.conversation import ConversationManager, MessageRole
from nightrun.api.datasets import save_upload, download_hf_dataset
from nightrun.spec.engine import SpecEngine
from nightrun.agent.runner import AgentRunner, RunnerConfig
from nightrun.config import get_settings


app = FastAPI(
    title="Nightrun API",
    description="Autonomous ML experimentation platform",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory stores (replace with DB in production)
conversation_mgr = ConversationManager()
sessions: dict[str, dict] = {}
runners: dict[str, AgentRunner] = {}
spec_engine = SpecEngine()


# --- Pydantic models ---

class CreateSessionRequest(BaseModel):
    framework: str
    base_model: str
    dataset_path: str
    config: dict = {}
    metric_name: str = "accuracy"
    seeds: list[int] = [42]
    max_depth: int = 5
    budget_gpu_hours: Optional[float] = None
    dry_run: bool = True


class MessageRequest(BaseModel):
    content: str


class HFDatasetRequest(BaseModel):
    dataset_id: str
    split: str = "train"


# --- Health ---

@app.get("/health")
async def health():
    return {"status": "healthy", "version": "0.1.0"}


# --- Sessions ---

@app.post("/sessions")
async def create_session(req: CreateSessionRequest):
    validation = spec_engine.validate(req.model_dump())
    if not validation.valid:
        raise HTTPException(400, detail={"errors": validation.errors})

    session_id = str(uuid.uuid4())
    spec = spec_engine.build_spec(req.model_dump())

    sessions[session_id] = {
        "id": session_id,
        "status": "pending",
        "spec": req.model_dump(),
        "results": [],
        "best_score": None,
        "best_node_id": None,
    }

    return {"session_id": session_id, "status": "pending", "warnings": validation.warnings}


@app.get("/sessions/{session_id}")
async def get_session(session_id: str):
    if session_id not in sessions:
        raise HTTPException(404, detail="Session not found")
    return sessions[session_id]


@app.post("/sessions/{session_id}/start")
async def start_session(session_id: str, background_tasks: BackgroundTasks):
    if session_id not in sessions:
        raise HTTPException(404, detail="Session not found")

    session = sessions[session_id]
    if session["status"] == "running":
        raise HTTPException(400, detail="Session already running")

    spec = spec_engine.build_spec(session["spec"])
    settings = get_settings()

    runner_config = RunnerConfig(
        dry_run=session["spec"].get("dry_run", True),
        max_depth=spec.max_depth,
        anthropic_api_key=settings.anthropic_api_key,
    )

    runner = AgentRunner(spec, runner_config)
    runners[session_id] = runner
    session["status"] = "running"

    async def run_experiment():
        try:
            results = await runner.run()
            session["results"] = [
                {
                    "node_id": r.node_id,
                    "hypothesis": r.hypothesis,
                    "config_patch": r.config_patch,
                    "metric_value": r.metric_value,
                    "caei_score": r.caei_score,
                    "p_value": r.p_value,
                    "depth": r.depth,
                    "parent_id": r.parent_id,
                }
                for r in results
            ]
            if results:
                best = max(results, key=lambda r: r.metric_value or 0)
                session["best_score"] = best.metric_value
                session["best_node_id"] = best.node_id
            session["status"] = "completed"
        except Exception as e:
            session["status"] = "failed"
            session["error"] = str(e)

    background_tasks.add_task(run_experiment)
    return {"status": "running", "session_id": session_id}


@app.post("/sessions/{session_id}/stop")
async def stop_session(session_id: str):
    if session_id not in runners:
        raise HTTPException(404, detail="No active runner for session")

    runners[session_id].stop()
    sessions[session_id]["status"] = "cancelled"
    return {"status": "cancelled"}


@app.get("/sessions/{session_id}/tree")
async def get_tree(session_id: str):
    if session_id not in sessions:
        raise HTTPException(404, detail="Session not found")

    results = sessions[session_id].get("results", [])

    # Build tree structure
    nodes = {}
    for r in results:
        nodes[r["node_id"]] = {
            **r,
            "children": [],
        }

    roots = []
    for r in results:
        if r["parent_id"] and r["parent_id"] in nodes:
            nodes[r["parent_id"]]["children"].append(nodes[r["node_id"]])
        else:
            roots.append(nodes[r["node_id"]])

    return {"tree": roots, "total_nodes": len(results)}


# --- Datasets ---

@app.post("/datasets")
async def upload_dataset(file: UploadFile = File(...)):
    content = await file.read()
    info = await save_upload(file.filename, content)
    return {
        "name": info.name,
        "sha256": info.sha256,
        "row_count": info.row_count,
        "format": info.format,
        "storage_path": info.storage_path,
    }


@app.post("/datasets/hf")
async def download_hf(req: HFDatasetRequest):
    try:
        settings = get_settings()
        info = await download_hf_dataset(req.dataset_id, req.split, settings.hf_token)
        return {
            "name": info.name,
            "sha256": info.sha256,
            "row_count": info.row_count,
            "format": info.format,
            "hf_dataset_id": info.hf_dataset_id,
        }
    except RuntimeError as e:
        raise HTTPException(400, detail=str(e))


# --- Conversations ---

@app.post("/conversations/{session_id}/message")
async def send_message(session_id: str, req: MessageRequest):
    conv = conversation_mgr.get_or_create(session_id)
    user_msg = conv.add_message(MessageRole.USER, req.content)

    # Auto-respond with spec summary if gathering
    if conv.state.value == "gathering_spec":
        agent_msg = conv.add_message(
            MessageRole.AGENT,
            f"Received. {conv.get_spec_summary()}"
        )
        return {"user_message": user_msg.content, "agent_response": agent_msg.content}

    return {"user_message": user_msg.content}


@app.get("/conversations/{session_id}/history")
async def get_history(session_id: str):
    conv = conversation_mgr.get(session_id)
    if not conv:
        raise HTTPException(404, detail="Conversation not found")
    return {
        "messages": [
            {"role": m.role.value, "content": m.content}
            for m in conv.get_history()
        ],
        "state": conv.state.value,
    }
