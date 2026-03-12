"""Conversation API - manages chat interactions with the agent.

Handles the back-and-forth between user and agent,
including spec refinement through natural language.
"""
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


class MessageRole(str, Enum):
    USER = "user"
    AGENT = "agent"
    SYSTEM = "system"


@dataclass
class Message:
    role: MessageRole
    content: str
    metadata: dict = field(default_factory=dict)


class ConversationState(str, Enum):
    GATHERING_SPEC = "gathering_spec"
    REVIEWING_SPEC = "reviewing_spec"
    RUNNING = "running"
    COMPLETED = "completed"


class Conversation:
    """Manages a conversation for experiment setup and monitoring."""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.messages: list[Message] = []
        self.state = ConversationState.GATHERING_SPEC
        self.spec_draft: dict = {}

    def add_message(self, role: MessageRole, content: str, metadata: Optional[dict] = None) -> Message:
        msg = Message(role=role, content=content, metadata=metadata or {})
        self.messages.append(msg)
        return msg

    def get_history(self, max_messages: Optional[int] = None) -> list[Message]:
        if max_messages:
            return self.messages[-max_messages:]
        return list(self.messages)

    def update_spec(self, updates: dict) -> None:
        """Update the spec draft with new values."""
        self.spec_draft.update(updates)

    def get_spec_summary(self) -> str:
        """Get a human-readable summary of the current spec."""
        if not self.spec_draft:
            return "No spec configured yet."

        lines = ["Current spec:"]
        for key, value in self.spec_draft.items():
            lines.append(f"  {key}: {value}")
        return "\n".join(lines)

    def transition(self, new_state: ConversationState) -> None:
        self.state = new_state


class ConversationManager:
    """Manages multiple conversations."""

    def __init__(self):
        self._conversations: dict[str, Conversation] = {}

    def get_or_create(self, session_id: str) -> Conversation:
        if session_id not in self._conversations:
            self._conversations[session_id] = Conversation(session_id)
        return self._conversations[session_id]

    def get(self, session_id: str) -> Optional[Conversation]:
        return self._conversations.get(session_id)

    def delete(self, session_id: str) -> bool:
        if session_id in self._conversations:
            del self._conversations[session_id]
            return True
        return False
