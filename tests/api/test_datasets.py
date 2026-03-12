import pytest
import tempfile
import os
from nightrun.api.datasets import (
    compute_sha256, count_rows, detect_format, save_upload
)


class TestComputeSHA256:
    def test_known_content(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("hello world")
            f.flush()
            sha = compute_sha256(f.name)
        os.unlink(f.name)
        assert len(sha) == 64

    def test_deterministic(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("test content")
            f.flush()
            sha1 = compute_sha256(f.name)
            sha2 = compute_sha256(f.name)
        os.unlink(f.name)
        assert sha1 == sha2


class TestCountRows:
    def test_jsonl(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('{"a": 1}\n{"a": 2}\n{"a": 3}\n')
            f.flush()
            count = count_rows(f.name, "jsonl")
        os.unlink(f.name)
        assert count == 3

    def test_csv(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write('col1,col2\n1,2\n3,4\n')
            f.flush()
            count = count_rows(f.name, "csv")
        os.unlink(f.name)
        assert count == 2


class TestDetectFormat:
    def test_jsonl(self):
        assert detect_format("data.jsonl") == "jsonl"

    def test_csv(self):
        assert detect_format("data.csv") == "csv"

    def test_parquet(self):
        assert detect_format("data.parquet") == "parquet"


class TestSaveUpload:
    @pytest.mark.asyncio
    async def test_save(self):
        content = b'{"text": "hello"}\n{"text": "world"}\n'
        info = await save_upload("test.jsonl", content)
        assert info.format == "jsonl"
        assert info.row_count == 2
        assert len(info.sha256) == 64
        # cleanup
        if os.path.exists(info.storage_path):
            os.unlink(info.storage_path)
