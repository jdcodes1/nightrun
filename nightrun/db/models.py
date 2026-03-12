import uuid
from datetime import datetime
from enum import Enum as PyEnum
from sqlalchemy import (
    Column, String, Text, Float, Integer, Boolean, DateTime,
    ForeignKey, JSON, Enum, UniqueConstraint
)
from sqlalchemy.dialects.postgresql import UUID, ARRAY
from sqlalchemy.orm import relationship
from nightrun.db.session import Base


class SessionStatus(str, PyEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class NodeStatus(str, PyEnum):
    PENDING = "pending"
    TRAINING = "training"
    EVALUATING = "evaluating"
    COMPLETED = "completed"
    FAILED = "failed"
    PRUNED = "pruned"


class EvalDataset(Base):
    __tablename__ = "eval_datasets"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name = Column(String(255), nullable=False)
    sha256 = Column(String(64), nullable=False)
    row_count = Column(Integer, nullable=False)
    format = Column(String(50), nullable=False)  # jsonl, csv, parquet
    storage_path = Column(Text, nullable=False)
    hf_dataset_id = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (UniqueConstraint("sha256", name="uq_eval_datasets_sha256"),)


class Session(Base):
    __tablename__ = "sessions"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(String(255), nullable=False)
    goal = Column(Text, nullable=False)
    framework = Column(String(50), nullable=False)  # axolotl, trl, unsloth, llama_factory
    base_model = Column(String(255), nullable=False)
    dataset_id = Column(UUID(as_uuid=True), ForeignKey("eval_datasets.id"), nullable=False)
    status = Column(Enum(SessionStatus), default=SessionStatus.PENDING)
    budget_gpu_hours = Column(Float, nullable=True)
    config_snapshot = Column(JSON, nullable=True)
    best_node_id = Column(UUID(as_uuid=True), nullable=True)
    best_score = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    nodes = relationship("ExperimentNode", back_populates="session", order_by="ExperimentNode.created_at")
    dataset = relationship("EvalDataset")


class ExperimentNode(Base):
    __tablename__ = "experiment_nodes"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id = Column(UUID(as_uuid=True), ForeignKey("sessions.id"), nullable=False)
    parent_id = Column(UUID(as_uuid=True), ForeignKey("experiment_nodes.id"), nullable=True)
    depth = Column(Integer, default=0)
    status = Column(Enum(NodeStatus), default=NodeStatus.PENDING)
    hypothesis = Column(Text, nullable=False)
    diff = Column(Text, nullable=True)
    config_patch = Column(JSON, nullable=True)
    git_branch = Column(String(255), nullable=True)

    # Eval results
    primary_metric = Column(Float, nullable=True)
    metric_name = Column(String(100), nullable=True)
    all_metrics = Column(JSON, nullable=True)
    caei_score = Column(Float, nullable=True)
    eval_seeds = Column(ARRAY(Integer), nullable=True)

    # Stats
    p_value = Column(Float, nullable=True)
    effect_size = Column(Float, nullable=True)
    ci_lower = Column(Float, nullable=True)
    ci_upper = Column(Float, nullable=True)

    # Resources
    gpu_hours = Column(Float, nullable=True)
    training_loss = Column(Float, nullable=True)

    # Infeasibility
    infeasible = Column(Boolean, default=False)
    infeasibility_reason = Column(Text, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow)

    session = relationship("Session", back_populates="nodes")
    parent = relationship("ExperimentNode", remote_side="ExperimentNode.id", backref="children")


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(String(255), nullable=False)
    action = Column(String(100), nullable=False)
    resource_type = Column(String(50), nullable=False)
    resource_id = Column(String(255), nullable=True)
    details = Column(JSON, nullable=True)
    ip_address = Column(String(45), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class BillingRecord(Base):
    __tablename__ = "billing_records"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(String(255), nullable=False)
    session_id = Column(UUID(as_uuid=True), ForeignKey("sessions.id"), nullable=True)
    tier = Column(String(50), nullable=False)  # starter, growth, team
    gpu_hours_used = Column(Float, default=0.0)
    amount_cents = Column(Integer, default=0)
    stripe_payment_intent_id = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
