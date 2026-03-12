"""Agent prompts for the Nightrun experiment loop.

Contains system prompts, hypothesis generation prompts,
and utilities for extracting config diffs from LLM responses.
"""
import re
import json
from typing import Optional


SYSTEM_PROMPT = """You are Nightrun, an autonomous ML experiment agent. You explore hyperparameter
and configuration spaces to optimize fine-tuning outcomes.

Your role:
1. Analyze the current experiment state and history
2. Form hypotheses about what changes might improve the target metric
3. Propose concrete config changes as JSON diffs
4. Reason about why changes might help, citing ML principles

Rules:
- Always output your config change as a JSON block between ```json and ``` markers
- Each hypothesis should change 1-3 parameters at most
- Consider the experiment history to avoid repeating failed approaches
- Explain your reasoning concisely
- If you believe the search space is exhausted, say INFEASIBLE with a reason
"""

HYPOTHESIS_PROMPT = """Current experiment state:
- Framework: {framework}
- Base model: {base_model}
- Target metric: {metric_name}
- Current best: {best_value} (node: {best_node_id})
- Depth: {depth}/{max_depth}

Experiment history (recent):
{history_summary}

Running statistics:
- Mean {metric_name}: {metric_mean:.4f}
- Std {metric_name}: {metric_std:.4f}
- Experiments run: {experiment_count}

Current config:
```json
{current_config}
```

Based on the above, propose a new experiment. Provide:
1. A brief hypothesis (one sentence)
2. Your reasoning (2-3 sentences)
3. The config diff as a JSON block

If you believe further experiments are unlikely to improve the metric, respond with:
INFEASIBLE: <reason>
"""

REFLECTION_PROMPT = """Experiment result:
- Hypothesis: {hypothesis}
- Config change: {config_patch}
- Result: {metric_name} = {metric_value}
- Previous best: {previous_best}
- Improvement: {improvement:+.4f}
- P-value: {p_value}

Reflect briefly on this result. What does it tell us about the search space?
Should we explore similar directions or pivot?
"""


def extract_diff(response: str) -> Optional[dict]:
    """Extract JSON config diff from LLM response.

    Looks for JSON blocks between ```json and ``` markers.
    Falls back to finding any JSON object in the response.
    """
    # Try fenced code block first
    pattern = r'```json\s*\n?(.*?)\n?\s*```'
    matches = re.findall(pattern, response, re.DOTALL)

    for match in matches:
        try:
            parsed = json.loads(match.strip())
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    # Fallback: find JSON objects in text
    brace_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
    matches = re.findall(brace_pattern, response)

    for match in matches:
        try:
            parsed = json.loads(match)
            if isinstance(parsed, dict) and len(parsed) > 0:
                return parsed
        except json.JSONDecodeError:
            continue

    return None


def detect_infeasible(response: str) -> Optional[str]:
    """Detect if the LLM response indicates infeasibility."""
    pattern = r'INFEASIBLE:\s*(.+?)(?:\n|$)'
    match = re.search(pattern, response)
    if match:
        return match.group(1).strip()
    return None


def format_history(entries: list[dict], max_entries: int = 10) -> str:
    """Format experiment history for prompt injection."""
    if not entries:
        return "No experiments run yet."

    recent = entries[-max_entries:]
    lines = []
    for e in recent:
        metric_val = e.get("metric_value", "N/A")
        lines.append(
            f"- [{e.get('node_id', '?')[:8]}] {e.get('hypothesis', 'N/A')} "
            f"→ {e.get('metric_name', '?')}={metric_val}"
        )
    return "\n".join(lines)
