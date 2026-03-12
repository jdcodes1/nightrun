import pytest
from nightrun.api.conversation import (
    Conversation, ConversationManager, ConversationState, MessageRole
)


class TestConversation:
    def test_add_message(self):
        conv = Conversation("s1")
        msg = conv.add_message(MessageRole.USER, "Hello")
        assert msg.content == "Hello"
        assert len(conv.messages) == 1

    def test_history(self):
        conv = Conversation("s1")
        conv.add_message(MessageRole.USER, "msg1")
        conv.add_message(MessageRole.AGENT, "msg2")
        conv.add_message(MessageRole.USER, "msg3")
        assert len(conv.get_history(max_messages=2)) == 2

    def test_update_spec(self):
        conv = Conversation("s1")
        conv.update_spec({"framework": "trl"})
        conv.update_spec({"base_model": "llama-3"})
        assert conv.spec_draft["framework"] == "trl"
        assert conv.spec_draft["base_model"] == "llama-3"

    def test_transition(self):
        conv = Conversation("s1")
        assert conv.state == ConversationState.GATHERING_SPEC
        conv.transition(ConversationState.RUNNING)
        assert conv.state == ConversationState.RUNNING


class TestConversationManager:
    def test_get_or_create(self):
        mgr = ConversationManager()
        c1 = mgr.get_or_create("s1")
        c2 = mgr.get_or_create("s1")
        assert c1 is c2

    def test_delete(self):
        mgr = ConversationManager()
        mgr.get_or_create("s1")
        assert mgr.delete("s1")
        assert mgr.get("s1") is None
