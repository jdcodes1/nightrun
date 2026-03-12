"""Dataset upload and management API.

Handles file uploads, SHA-256 verification, and HuggingFace dataset downloads.
"""
import hashlib
import json
import os
from pathlib import Path
from dataclasses import dataclass
from typing import Optional


@dataclass
class DatasetInfo:
    name: str
    sha256: str
    row_count: int
    format: str
    storage_path: str
    hf_dataset_id: Optional[str] = None


UPLOAD_DIR = "/tmp/nightrun/datasets"


def compute_sha256(file_path: str) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()


def count_rows(file_path: str, fmt: str) -> int:
    """Count rows in a dataset file."""
    if fmt == "jsonl":
        with open(file_path) as f:
            return sum(1 for line in f if line.strip())
    elif fmt == "csv":
        with open(file_path) as f:
            return sum(1 for _ in f) - 1  # subtract header
    elif fmt == "parquet":
        try:
            import pandas as pd
            return len(pd.read_parquet(file_path))
        except ImportError:
            return -1
    return -1


def detect_format(filename: str) -> str:
    """Detect dataset format from filename."""
    lower = filename.lower()
    if lower.endswith('.jsonl'):
        return "jsonl"
    elif lower.endswith('.csv'):
        return "csv"
    elif lower.endswith('.parquet'):
        return "parquet"
    elif lower.endswith('.json'):
        return "json"
    return "unknown"


async def save_upload(filename: str, content: bytes) -> DatasetInfo:
    """Save an uploaded dataset file."""
    os.makedirs(UPLOAD_DIR, exist_ok=True)

    fmt = detect_format(filename)
    file_path = os.path.join(UPLOAD_DIR, filename)

    with open(file_path, 'wb') as f:
        f.write(content)

    sha = compute_sha256(file_path)
    rows = count_rows(file_path, fmt)

    return DatasetInfo(
        name=filename,
        sha256=sha,
        row_count=rows,
        format=fmt,
        storage_path=file_path,
    )


async def download_hf_dataset(
    dataset_id: str,
    split: str = "train",
    token: Optional[str] = None,
) -> DatasetInfo:
    """Download a dataset from HuggingFace Hub."""
    try:
        from datasets import load_dataset

        os.makedirs(UPLOAD_DIR, exist_ok=True)

        ds = load_dataset(dataset_id, split=split, token=token)

        file_path = os.path.join(UPLOAD_DIR, f"{dataset_id.replace('/', '_')}_{split}.jsonl")
        ds.to_json(file_path)

        sha = compute_sha256(file_path)

        return DatasetInfo(
            name=f"{dataset_id}/{split}",
            sha256=sha,
            row_count=len(ds),
            format="jsonl",
            storage_path=file_path,
            hf_dataset_id=dataset_id,
        )
    except ImportError:
        raise RuntimeError("Install 'datasets' package for HuggingFace support")
    except Exception as e:
        raise RuntimeError(f"Failed to download dataset: {e}")
