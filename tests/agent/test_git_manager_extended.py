"""Extended git manager tests."""
import pytest
import tempfile
import os
from nightrun.agent.git_manager import GitManager


class TestGitManagerExtended:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.gm = GitManager(self.tmpdir)

    def teardown_method(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_apply_config_yaml(self):
        self.gm.init_workspace("s1")
        result = self.gm.apply_config("s1", "config.yaml", {"lr": 0.001, "epochs": 3})
        assert result.success
        config_path = os.path.join(self.tmpdir, "s1", "config.yaml")
        assert os.path.exists(config_path)
        with open(config_path) as f:
            content = f.read()
        assert "0.001" in content

    def test_get_diff(self):
        self.gm.init_workspace("s1")
        self.gm.apply_config("s1", "config.json", {"lr": 0.001})
        diff = self.gm.get_diff("s1")
        # Diff might be empty if on same branch, but shouldn't error
        assert isinstance(diff, str)

    def test_get_diff_nonexistent(self):
        diff = self.gm.get_diff("nonexistent")
        assert diff == ""

    def test_create_branch_and_apply(self):
        self.gm.init_workspace("s1")
        br = self.gm.create_branch("s1", "abcdefgh12345678")
        assert br.success
        result = self.gm.apply_config("s1", "train.json", {"batch_size": 8})
        assert result.success
        assert result.commit_sha

    def test_cleanup_nonexistent(self):
        # Should not raise
        self.gm.cleanup("nonexistent-session")
