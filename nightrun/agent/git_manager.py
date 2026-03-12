"""Git manager for experiment workspaces.

Creates branches per experiment node, applies config diffs,
and manages the workspace directory.
"""
import os
import shutil
from pathlib import Path
from typing import Optional
from dataclasses import dataclass


@dataclass
class GitResult:
    success: bool
    branch: str = ""
    message: str = ""
    commit_sha: str = ""


class GitManager:
    """Manages git workspaces for experiments."""

    def __init__(self, workspace_root: str):
        self.workspace_root = Path(workspace_root)
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self._repo = None

    def init_workspace(self, session_id: str, repo_url: Optional[str] = None) -> GitResult:
        """Initialize a workspace for a session."""
        workspace = self.workspace_root / session_id

        if workspace.exists():
            return GitResult(success=True, message="Workspace already exists")

        workspace.mkdir(parents=True, exist_ok=True)

        try:
            import git
            if repo_url:
                self._repo = git.Repo.clone_from(repo_url, str(workspace))
            else:
                self._repo = git.Repo.init(str(workspace))
                # Create initial commit
                readme = workspace / "README.md"
                readme.write_text(f"# Nightrun Session {session_id}\n")
                self._repo.index.add(["README.md"])
                self._repo.index.commit("Initial commit")

            return GitResult(
                success=True,
                branch=str(self._repo.active_branch),
                message="Workspace initialized"
            )
        except Exception as e:
            return GitResult(success=False, message=str(e))

    def create_branch(self, session_id: str, node_id: str) -> GitResult:
        """Create a branch for an experiment node."""
        workspace = self.workspace_root / session_id
        branch_name = f"experiment/{node_id[:8]}"

        try:
            import git
            repo = git.Repo(str(workspace))
            branch = repo.create_head(branch_name)
            branch.checkout()
            return GitResult(success=True, branch=branch_name)
        except Exception as e:
            return GitResult(success=False, message=str(e))

    def apply_config(self, session_id: str, config_path: str, config_data: dict) -> GitResult:
        """Write config data to a file and commit."""
        workspace = self.workspace_root / session_id
        full_path = workspace / config_path
        full_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            import json, yaml
            if config_path.endswith(('.yml', '.yaml')):
                full_path.write_text(yaml.dump(config_data, default_flow_style=False))
            else:
                full_path.write_text(json.dumps(config_data, indent=2))

            import git
            repo = git.Repo(str(workspace))
            repo.index.add([config_path])
            commit = repo.index.commit(f"Apply config: {config_path}")

            return GitResult(
                success=True,
                branch=str(repo.active_branch),
                commit_sha=commit.hexsha[:8],
                message=f"Config applied to {config_path}"
            )
        except Exception as e:
            return GitResult(success=False, message=str(e))

    def get_diff(self, session_id: str, base_branch: str = "main") -> str:
        """Get diff between current branch and base."""
        workspace = self.workspace_root / session_id
        try:
            import git
            repo = git.Repo(str(workspace))
            base = repo.heads[base_branch] if base_branch in [h.name for h in repo.heads] else repo.heads[0]
            return repo.git.diff(base.commit)
        except Exception:
            return ""

    def cleanup(self, session_id: str) -> None:
        """Remove a session workspace."""
        workspace = self.workspace_root / session_id
        if workspace.exists():
            shutil.rmtree(workspace)
