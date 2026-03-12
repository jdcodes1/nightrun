"""Extended GitHub Actions tests."""
import pytest
from nightrun.integrations.github_actions import MultiGPUDetector, GitHubActionsTrigger


class TestMultiGPUExtended:
    def test_detect_gpus_no_nvidia(self):
        detector = MultiGPUDetector()
        result = detector.detect_gpus()
        # On non-GPU machine, should return available=False
        assert result["available"] is False
        assert "error" in result or result["gpus"] == []

    def test_single_gpu_strategy(self):
        detector = MultiGPUDetector()
        config = detector.get_distributed_config(1, "auto")
        assert config["distributed_type"] == "MULTI_GPU"  # ddp for < 4

    def test_single_gpu_explicit(self):
        detector = MultiGPUDetector()
        config = detector.get_distributed_config(1, "single")
        assert config["distributed_type"] == "NO"
        assert config["num_processes"] == 1


class TestGitHubActionsTriggerExtended:
    def test_generate_workflow_different_framework(self):
        trigger = GitHubActionsTrigger()
        yaml = trigger.generate_workflow_yaml("axolotl")
        assert "nightrun" in yaml.lower()
