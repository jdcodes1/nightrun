"""BYOC - Bring Your Own Compute.

Allows users to connect their own GPU resources for training.
Manages agent registration, queue attachment, and job dispatch.
"""
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum
import uuid


class AgentStatus(str, Enum):
    IDLE = "idle"
    BUSY = "busy"
    OFFLINE = "offline"
    ERROR = "error"


@dataclass
class ComputeAgent:
    """A registered compute agent (GPU worker)."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = ""
    gpu_type: str = ""
    gpu_count: int = 1
    vram_gb: float = 0.0
    status: AgentStatus = AgentStatus.IDLE
    current_job_id: Optional[str] = None
    docker_image: Optional[str] = None
    labels: dict = field(default_factory=dict)


@dataclass
class ComputeJob:
    """A job to be dispatched to a compute agent."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str = ""
    node_id: str = ""
    config: dict = field(default_factory=dict)
    docker_command: str = ""
    status: str = "pending"
    agent_id: Optional[str] = None
    result: Optional[dict] = None


class BYOCManager:
    """Manages BYOC compute agents and job dispatch."""

    def __init__(self):
        self.agents: dict[str, ComputeAgent] = {}
        self.job_queue: list[ComputeJob] = []
        self.completed_jobs: list[ComputeJob] = []

    def register_agent(self, name: str, gpu_type: str, gpu_count: int = 1,
                       vram_gb: float = 0.0, docker_image: Optional[str] = None,
                       labels: Optional[dict] = None) -> ComputeAgent:
        """Register a new compute agent."""
        agent = ComputeAgent(
            name=name,
            gpu_type=gpu_type,
            gpu_count=gpu_count,
            vram_gb=vram_gb,
            docker_image=docker_image,
            labels=labels or {},
        )
        self.agents[agent.id] = agent
        return agent

    def unregister_agent(self, agent_id: str) -> bool:
        if agent_id in self.agents:
            del self.agents[agent_id]
            return True
        return False

    def submit_job(self, session_id: str, node_id: str, config: dict,
                   docker_command: str = "") -> ComputeJob:
        """Submit a job to the queue."""
        job = ComputeJob(
            session_id=session_id,
            node_id=node_id,
            config=config,
            docker_command=docker_command or self._build_docker_command(config),
        )
        self.job_queue.append(job)
        return job

    def dispatch_next(self) -> Optional[tuple[ComputeJob, ComputeAgent]]:
        """Dispatch next queued job to an available agent."""
        idle_agents = [a for a in self.agents.values() if a.status == AgentStatus.IDLE]
        if not idle_agents or not self.job_queue:
            return None

        job = self.job_queue.pop(0)
        agent = idle_agents[0]

        job.agent_id = agent.id
        job.status = "running"
        agent.status = AgentStatus.BUSY
        agent.current_job_id = job.id

        return job, agent

    def complete_job(self, job_id: str, result: dict) -> Optional[ComputeJob]:
        """Mark a job as completed with results."""
        # Find in running jobs
        for agent in self.agents.values():
            if agent.current_job_id == job_id:
                agent.status = AgentStatus.IDLE
                agent.current_job_id = None

                job = ComputeJob(id=job_id, status="completed", result=result)
                self.completed_jobs.append(job)
                return job
        return None

    def get_queue_status(self) -> dict:
        return {
            "agents_total": len(self.agents),
            "agents_idle": sum(1 for a in self.agents.values() if a.status == AgentStatus.IDLE),
            "agents_busy": sum(1 for a in self.agents.values() if a.status == AgentStatus.BUSY),
            "jobs_queued": len(self.job_queue),
            "jobs_completed": len(self.completed_jobs),
        }

    def _build_docker_command(self, config: dict) -> str:
        """Build docker run command for a training job."""
        image = config.get("docker_image", "nightrun/trainer:latest")
        gpu_flag = "--gpus all"
        env_flags = " ".join(f"-e {k}={v}" for k, v in config.items() if isinstance(v, (str, int, float)))
        return f"docker run {gpu_flag} {env_flags} {image}"
