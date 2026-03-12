import pytest
from nightrun.agent.prompts import extract_diff, detect_infeasible, format_history


class TestExtractDiff:
    def test_fenced_json(self):
        response = 'I suggest changing learning rate.\n```json\n{"learning_rate": 1e-4, "warmup_steps": 100}\n```\nThis should help.'
        diff = extract_diff(response)
        assert diff == {"learning_rate": 1e-4, "warmup_steps": 100}

    def test_no_json(self):
        assert extract_diff("No JSON here") is None

    def test_invalid_json(self):
        response = '```json\n{not valid json}\n```'
        assert extract_diff(response) is None

    def test_fallback_inline_json(self):
        response = 'Try this: {"lr": 0.001} for better results'
        diff = extract_diff(response)
        assert diff == {"lr": 0.001}

    def test_multiple_json_blocks(self):
        response = '```json\n{"a": 1}\n```\nIgnore that, use this:\n```json\n{"b": 2}\n```'
        diff = extract_diff(response)
        assert diff == {"a": 1}


class TestDetectInfeasible:
    def test_infeasible_detected(self):
        response = "INFEASIBLE: The learning rate search space is exhausted."
        reason = detect_infeasible(response)
        assert reason == "The learning rate search space is exhausted."

    def test_not_infeasible(self):
        assert detect_infeasible("Let's try another approach") is None


class TestFormatHistory:
    def test_empty(self):
        assert format_history([]) == "No experiments run yet."

    def test_with_entries(self):
        entries = [{"node_id": "abc12345", "hypothesis": "lr=1e-4", "metric_name": "acc", "metric_value": 0.85}]
        result = format_history(entries)
        assert "abc12345" in result
        assert "0.85" in result
