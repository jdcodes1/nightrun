"""HuggingFace dataset ID support with SHA-256 verification.

Downloads datasets from HuggingFace Hub, verifies integrity,
and stores them locally for use in experiments.
"""
import hashlib
import os
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Optional


@dataclass
class HFDatasetResult:
    dataset_id: str
    split: str
    local_path: str
    sha256: str
    row_count: int
    verified: bool


CACHE_DIR = "/tmp/nightrun/hf_cache"


def compute_file_sha256(path: str) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: str, expected_sha: str) -> bool:
    """Verify file integrity against expected SHA-256."""
    actual = compute_file_sha256(path)
    return actual == expected_sha


async def download_and_verify(
    dataset_id: str,
    split: str = "train",
    expected_sha: Optional[str] = None,
    token: Optional[str] = None,
) -> HFDatasetResult:
    """Download a HuggingFace dataset, convert to JSONL, and verify SHA-256."""
    os.makedirs(CACHE_DIR, exist_ok=True)

    safe_name = dataset_id.replace("/", "__")
    local_path = os.path.join(CACHE_DIR, f"{safe_name}_{split}.jsonl")

    # Check cache
    if os.path.exists(local_path) and expected_sha:
        if verify_sha256(local_path, expected_sha):
            row_count = sum(1 for line in open(local_path) if line.strip())
            return HFDatasetResult(
                dataset_id=dataset_id,
                split=split,
                local_path=local_path,
                sha256=expected_sha,
                row_count=row_count,
                verified=True,
            )

    try:
        from datasets import load_dataset
        ds = load_dataset(dataset_id, split=split, token=token)
        ds.to_json(local_path)

        sha = compute_file_sha256(local_path)
        verified = sha == expected_sha if expected_sha else True

        return HFDatasetResult(
            dataset_id=dataset_id,
            split=split,
            local_path=local_path,
            sha256=sha,
            row_count=len(ds),
            verified=verified,
        )
    except ImportError:
        raise RuntimeError("Install 'datasets' package: pip install datasets")
    except Exception as e:
        raise RuntimeError(f"Failed to download {dataset_id}: {e}")


def list_cached_datasets() -> list[dict]:
    """List locally cached HF datasets."""
    if not os.path.exists(CACHE_DIR):
        return []

    results = []
    for f in os.listdir(CACHE_DIR):
        if f.endswith('.jsonl'):
            path = os.path.join(CACHE_DIR, f)
            results.append({
                "filename": f,
                "path": path,
                "sha256": compute_file_sha256(path),
                "size_bytes": os.path.getsize(path),
            })
    return results
