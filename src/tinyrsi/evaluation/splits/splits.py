"""4-tier zero-leakage split builder (Plane 3).

dev_diag (visible) / cand_select (internal) / promo_gate (blind, gate-only) /
sealed_final (locked) + anchor (fixed non-regression suite).
See docs/benchmarks.md §3. Manifests are hashed; overlaps fail CI.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from typing import Any, Dict, List


def _fmt(rows) -> List[Dict[str, Any]]:
    return [
        {
            "task_id": f"mbpp_{r['task_id']}",
            "prompt": r["prompt"],
            "test_imports": r.get("test_imports", []),
            "test_list": r["test_list"],
            "reference_code": r["code"],
        }
        for r in rows
    ]


def manifest_hash(splits: Dict[str, List[Dict[str, Any]]]) -> str:
    """SHA-256 over canonical JSON of task_id lists (leakage audit)."""
    canonical = {k: sorted(t["task_id"] for t in v) for k, v in splits.items()}
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()


def check_disjoint(splits: Dict[str, List[Dict[str, Any]]]) -> None:
    """Raise if any task_id appears in more than one tier (except anchor subset rule)."""
    seen: Dict[str, str] = {}
    for tier, tasks in splits.items():
        for t in tasks:
            tid = t["task_id"]
            if tid in seen and seen[tid] != tier:
                # anchor is an intentional subset of cand_select in v0 — allow that one overlap
                if {seen[tid], tier} == {"anchor", "cand_select"}:
                    continue
                raise ValueError(f"Leakage: {tid} in both {seen[tid]} and {tier}")
            seen[tid] = tier


def build_splits(root: str, seed: int = 42) -> Dict[str, List[Dict[str, Any]]]:
    """Build (or load cached) MBPP 4-tier splits. Requires datasets + internet on first run."""
    from datasets import load_dataset

    split_path = os.path.join(root, "splits", "mbpp_4tier.json")
    if os.path.exists(split_path):
        with open(split_path) as f:
            return json.load(f)

    ds = load_dataset("mbpp", "sanitized", split="test")
    items = _fmt(ds)
    rng = random.Random(seed)
    rng.shuffle(items)

    val_ds = load_dataset("mbpp", "sanitized", split="validation")
    train_ds = load_dataset("mbpp", "sanitized", split="train")

    splits = {
        "dev_diag": _fmt(train_ds),
        "cand_select": _fmt(val_ds),
        "promo_gate": items[:130],
        "sealed_final": items[130:],
        "anchor": _fmt(val_ds)[:25],
    }
    check_disjoint(splits)
    os.makedirs(os.path.dirname(split_path), exist_ok=True)
    with open(split_path, "w") as f:
        json.dump(splits, f, indent=2)
    with open(split_path + ".sha256", "w") as f:
        f.write(manifest_hash(splits) + "\n")
    print({k: len(v) for k, v in splits.items()}, "| hash:", manifest_hash(splits)[:12])
    return splits
