"""Manifest construction and SHA-256 hashing for ARDIV-Compose splits.

The manifest pins every task that enters a split so the exact same set is used
across arms and scales, and so sealed transfers cannot be regenerated differently
after the fact.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from .generator import TaskRecord


def task_to_manifest_entry(task: TaskRecord) -> Dict[str, Any]:
    """Serialize a task for the manifest, EXCLUDING model-hidden fields from the
    prompt view but retaining oracle fields. The full record (incl. reference code
    and hidden tests) is stored separately keyed by task_id; the manifest lists
    task_id, family, split, template_id, seed, size, difficulty, canonical_hash,
    and structural tags for analysis.
    """
    return {
        "task_id": task.task_id,
        "family": task.family,
        "split": task.split,
        "template_id": task.template_id,
        "seed": task.seed,
        "size": task.size,
        "difficulty": task.difficulty,
        "structural_tags": task.metadata["structural_tags"],
        "canonical_hash": task.canonical_hash,
        "entry_point": task.entry_point,
    }


def build_manifest(tasks: List[TaskRecord]) -> Dict[str, Any]:
    entries = sorted((task_to_manifest_entry(t) for t in tasks), key=lambda e: e["task_id"])
    manifest = {
        "schema": "ardiv_compose_manifest_v1",
        "num_tasks": len(entries),
        "task_ids": [e["task_id"] for e in entries],
        "entries": entries,
    }
    return manifest


def manifest_sha256(manifest: Dict[str, Any]) -> str:
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def write_manifest(
    manifest: Dict[str, Any],
    path: str | Path,
    write_full_records: Dict[str, TaskRecord] | None = None,
) -> str:
    """Write manifest JSON + a sibling `.sha256` file. Returns the SHA-256 digest.

    If ``write_full_records`` is given, also writes a ``<stem>.records.jsonl``
    with the full task records (reference code, hidden tests) for oracle use.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = manifest_sha256(manifest)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    sha_path = path.with_suffix(path.suffix + ".sha256")
    sha_path.write_text(digest + "\n", encoding="utf-8")

    if write_full_records is not None:
        rec_path = path.with_suffix(".records.jsonl")
        with open(rec_path, "w", encoding="utf-8") as f:
            for tid, task in write_full_records.items():
                f.write(json.dumps(asdict(task), sort_keys=True) + "\n")

    return digest
