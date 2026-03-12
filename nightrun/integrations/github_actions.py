"""GitHub Actions trigger - workflow dispatch for session creation.

Enables triggering Nightrun experiment sessions from GitHub Actions
workflows via repository_dispatch events.
"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class GitHubActionsConfig:
    repo_owner: str = ""
    repo_name: str = ""
    token: str = ""
    workflow_file: str = "nightrun.yml"


class GitHubActionsTrigger:
    """Triggers and monitors GitHub Actions workflows for Nightrun."""

    def __init__(self, config: Optional[GitHubActionsConfig] = None):
        self.config = config or GitHubActionsConfig()

    async def trigger_workflow(self, session_config: dict, ref: str = "main") -> dict:
        """Trigger a GitHub Actions workflow dispatch."""
        if not self.config.token:
            return {"status": "skipped", "reason": "no GitHub token"}

        try:
            import httpx
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    f"https://api.github.com/repos/{self.config.repo_owner}/{self.config.repo_name}/actions/workflows/{self.config.workflow_file}/dispatches",
                    headers={
                        "Authorization": f"token {self.config.token}",
                        "Accept": "application/vnd.github.v3+json",
                    },
                    json={
                        "ref": ref,
                        "inputs": {
                            "session_config": str(session_config),
                        },
                    },
                )
                if resp.status_code == 204:
                    return {"status": "triggered", "ref": ref}
                return {"status": "error", "code": resp.status_code, "body": resp.text}
        except Exception as e:
            return {"status": "error", "reason": str(e)}

    def generate_workflow_yaml(self, framework: str = "trl") -> str:
        """Generate a GitHub Actions workflow YAML for Nightrun."""
        return f"""name: Nightrun Experiment
on:
  workflow_dispatch:
    inputs:
      session_config:
        description: 'Session configuration JSON'
        required: true
        type: string

jobs:
  run-experiment:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'

      - name: Install Nightrun
        run: pip install nightrun[all]

      - name: Run Experiment
        env:
          NIGHTRUN_API_URL: ${{{{ secrets.NIGHTRUN_API_URL }}}}
          NIGHTRUN_API_KEY: ${{{{ secrets.NIGHTRUN_API_KEY }}}}
        run: |
          python -c "
          import json, httpx
          config = json.loads('${{{{ github.event.inputs.session_config }}}}')
          resp = httpx.post(
              f'{{NIGHTRUN_API_URL}}/sessions',
              json=config,
          )
          print(resp.json())
          "
"""


class MultiGPUDetector:
    """Detects and configures multi-GPU training setup for BYOC."""

    def detect_gpus(self) -> dict:
        """Detect available GPUs and their capabilities."""
        try:
            import subprocess
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,index", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10,
            )
            if result.returncode != 0:
                return {"available": False, "gpus": [], "error": result.stderr}

            gpus = []
            for line in result.stdout.strip().split('\n'):
                parts = [p.strip() for p in line.split(',')]
                if len(parts) >= 3:
                    gpus.append({
                        "name": parts[0],
                        "memory": parts[1],
                        "index": int(parts[2]),
                    })

            return {
                "available": len(gpus) > 0,
                "count": len(gpus),
                "gpus": gpus,
                "multi_gpu": len(gpus) > 1,
                "recommended_strategy": "fsdp" if len(gpus) >= 4 else "ddp" if len(gpus) > 1 else "single",
            }
        except Exception as e:
            return {"available": False, "gpus": [], "error": str(e)}

    def get_distributed_config(self, gpu_count: int, strategy: str = "auto") -> dict:
        """Generate distributed training config."""
        if strategy == "auto":
            strategy = "fsdp" if gpu_count >= 4 else "ddp"

        if strategy == "fsdp":
            return {
                "distributed_type": "FSDP",
                "fsdp_config": {
                    "fsdp_auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
                    "fsdp_backward_prefetch": "BACKWARD_PRE",
                    "fsdp_offload_params": False,
                    "fsdp_sharding_strategy": "FULL_SHARD",
                },
                "num_processes": gpu_count,
            }
        elif strategy == "ddp":
            return {
                "distributed_type": "MULTI_GPU",
                "num_processes": gpu_count,
            }
        else:
            return {"distributed_type": "NO", "num_processes": 1}
