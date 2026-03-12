"""Extended dataset tests for uncovered paths."""
import pytest
import tempfile
import os
from nightrun.api.datasets import count_rows, detect_format, save_upload


class TestCountRowsExtended:
    def test_parquet_no_pandas(self):
        # This tests the ImportError path or actual pandas path
        result = count_rows("/nonexistent.parquet", "parquet")
        assert result == -1

    def test_unknown_format(self):
        result = count_rows("/tmp/something", "unknown")
        assert result == -1


class TestDetectFormatExtended:
    def test_json(self):
        assert detect_format("data.json") == "json"

    def test_unknown(self):
        assert detect_format("data.xyz") == "unknown"

    def test_case_insensitive(self):
        assert detect_format("DATA.JSONL") == "jsonl"
        assert detect_format("DATA.CSV") == "csv"


class TestSaveUploadExtended:
    @pytest.mark.asyncio
    async def test_save_csv(self):
        content = b"col1,col2\n1,2\n3,4\n"
        info = await save_upload("test.csv", content)
        assert info.format == "csv"
        assert info.row_count == 2
        if os.path.exists(info.storage_path):
            os.unlink(info.storage_path)

    @pytest.mark.asyncio
    async def test_save_json(self):
        content = b'[{"a": 1}, {"a": 2}]'
        info = await save_upload("test.json", content)
        assert info.format == "json"
        if os.path.exists(info.storage_path):
            os.unlink(info.storage_path)
