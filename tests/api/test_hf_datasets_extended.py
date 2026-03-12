"""Extended HF dataset tests."""
import pytest
import tempfile
import os
from nightrun.api.hf_datasets import (
    compute_file_sha256, verify_sha256, list_cached_datasets, CACHE_DIR
)


class TestVerifySHA256:
    def test_correct_hash(self):
        with tempfile.NamedTemporaryFile(mode='w', delete=False) as f:
            f.write("test content")
            f.flush()
            sha = compute_file_sha256(f.name)
            assert verify_sha256(f.name, sha)
        os.unlink(f.name)

    def test_wrong_hash(self):
        with tempfile.NamedTemporaryFile(mode='w', delete=False) as f:
            f.write("test content")
            f.flush()
            assert not verify_sha256(f.name, "deadbeef" * 8)
        os.unlink(f.name)


class TestListCachedDatasets:
    def test_nonexistent_dir(self):
        # Should return empty list for nonexistent dir
        import nightrun.api.hf_datasets as mod
        original = mod.CACHE_DIR
        mod.CACHE_DIR = "/tmp/nightrun_test_nonexistent_dir_12345"
        result = list_cached_datasets()
        mod.CACHE_DIR = original
        assert result == []

    def test_with_cached_files(self):
        cache_dir = tempfile.mkdtemp()
        # Create a fake cached file
        with open(os.path.join(cache_dir, "test.jsonl"), 'w') as f:
            f.write('{"text": "hello"}\n')

        import nightrun.api.hf_datasets as mod
        original = mod.CACHE_DIR
        mod.CACHE_DIR = cache_dir
        result = list_cached_datasets()
        mod.CACHE_DIR = original

        assert len(result) == 1
        assert result[0]["filename"] == "test.jsonl"
        assert "sha256" in result[0]
        assert "size_bytes" in result[0]

        import shutil
        shutil.rmtree(cache_dir)
