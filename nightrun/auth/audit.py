"""SOC 2 Type 1 compliance - audit logging and access controls.

Provides comprehensive audit logging for all user actions
and system events to meet SOC 2 requirements.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional
from enum import Enum
import json
import uuid


class AuditAction(str, Enum):
    # Authentication
    LOGIN = "auth.login"
    LOGOUT = "auth.logout"
    LOGIN_FAILED = "auth.login_failed"

    # Sessions
    SESSION_CREATE = "session.create"
    SESSION_START = "session.start"
    SESSION_STOP = "session.stop"
    SESSION_DELETE = "session.delete"

    # Data
    DATASET_UPLOAD = "data.upload"
    DATASET_DELETE = "data.delete"
    MODEL_EXPORT = "model.export"

    # Admin
    USER_CREATE = "admin.user_create"
    USER_DELETE = "admin.user_delete"
    PERMISSION_CHANGE = "admin.permission_change"
    CONFIG_CHANGE = "admin.config_change"


@dataclass
class AuditEntry:
    """A single audit log entry."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    user_id: str = ""
    action: str = ""
    resource_type: str = ""
    resource_id: str = ""
    ip_address: str = ""
    user_agent: str = ""
    details: dict = field(default_factory=dict)
    success: bool = True


class AuditLogger:
    """SOC 2 compliant audit logger."""

    def __init__(self):
        self._entries: list[AuditEntry] = []

    def log(self, action: AuditAction, user_id: str, resource_type: str = "",
            resource_id: str = "", ip_address: str = "", details: Optional[dict] = None,
            success: bool = True) -> AuditEntry:
        """Record an audit event."""
        entry = AuditEntry(
            user_id=user_id,
            action=action.value,
            resource_type=resource_type,
            resource_id=resource_id,
            ip_address=ip_address,
            details=details or {},
            success=success,
        )
        self._entries.append(entry)
        return entry

    def query(self, user_id: Optional[str] = None, action: Optional[str] = None,
              resource_type: Optional[str] = None, limit: int = 100) -> list[AuditEntry]:
        """Query audit log entries."""
        results = self._entries
        if user_id:
            results = [e for e in results if e.user_id == user_id]
        if action:
            results = [e for e in results if e.action == action]
        if resource_type:
            results = [e for e in results if e.resource_type == resource_type]
        return results[-limit:]

    def export_json(self) -> str:
        """Export audit log as JSON for compliance reporting."""
        return json.dumps([{
            "id": e.id,
            "timestamp": e.timestamp,
            "user_id": e.user_id,
            "action": e.action,
            "resource_type": e.resource_type,
            "resource_id": e.resource_id,
            "ip_address": e.ip_address,
            "details": e.details,
            "success": e.success,
        } for e in self._entries], indent=2)

    def get_user_activity_summary(self, user_id: str) -> dict:
        """Get activity summary for a user."""
        user_entries = [e for e in self._entries if e.user_id == user_id]
        action_counts = {}
        for e in user_entries:
            action_counts[e.action] = action_counts.get(e.action, 0) + 1
        return {
            "user_id": user_id,
            "total_actions": len(user_entries),
            "action_counts": action_counts,
            "last_activity": user_entries[-1].timestamp if user_entries else None,
        }


class AccessControl:
    """Role-based access control for SOC 2 compliance."""

    ROLE_PERMISSIONS = {
        "admin": {"*"},
        "user": {
            "session.create", "session.start", "session.stop",
            "data.upload", "model.export",
        },
        "viewer": {"session.view", "data.view"},
    }

    def __init__(self):
        self._user_roles: dict[str, set[str]] = {}

    def assign_role(self, user_id: str, role: str) -> None:
        if user_id not in self._user_roles:
            self._user_roles[user_id] = set()
        self._user_roles[user_id].add(role)

    def check_permission(self, user_id: str, action: str) -> bool:
        """Check if user has permission for an action."""
        roles = self._user_roles.get(user_id, {"viewer"})
        for role in roles:
            perms = self.ROLE_PERMISSIONS.get(role, set())
            if "*" in perms or action in perms:
                return True
        return False

    def get_user_roles(self, user_id: str) -> set[str]:
        return self._user_roles.get(user_id, set())
