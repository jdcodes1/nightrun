import pytest
import tempfile
import os
from nightrun.agent.git_manager import GitManager


class TestGitManager:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.gm = GitManager(self.tmpdir)

    def teardown_method(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_init_workspace(self):
        result = self.gm.init_workspace("session-1")
        assert result.success
        assert os.path.exists(os.path.join(self.tmpdir, "session-1"))

    def test_init_workspace_idempotent(self):
        self.gm.init_workspace("session-1")
        result = self.gm.init_workspace("session-1")
        assert result.success

    def test_create_branch(self):
        self.gm.init_workspace("session-1")
        result = self.gm.create_branch("session-1", "node-abc12345")
        assert result.success
        assert "experiment/" in result.branch

    def test_apply_config_json(self):
        self.gm.init_workspace("session-1")
        result = self.gm.apply_config("session-1", "config.json", {"lr": 0.001})
        assert result.success
        config_path = os.path.join(self.tmpdir, "session-1", "config.json")
        assert os.path.exists(config_path)

    def test_cleanup(self):
        self.gm.init_workspace("session-1")
        self.gm.cleanup("session-1")
        assert not os.path.exists(os.path.join(self.tmpdir, "session-1"))
