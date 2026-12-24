"""Split leakage tests — disjointness + hash stability (no GPU, no network)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tinyrsi.evaluation.splits.splits import check_disjoint, manifest_hash


def _task(tid):
    return {"task_id": tid, "prompt": "", "test_imports": [], "test_list": [], "reference_code": ""}


def test_disjoint_ok():
    splits = {"dev_diag": [_task("a")], "promo_gate": [_task("b")], "sealed_final": [_task("c")]}
    check_disjoint(splits)  # must not raise


def test_disjoint_leakage_raises():
    splits = {"dev_diag": [_task("a")], "promo_gate": [_task("a")]}
    try:
        check_disjoint(splits)
    except ValueError:
        return
    raise AssertionError("leakage not detected")


def test_hash_stable():
    splits = {"dev_diag": [_task("a"), _task("b")]}
    assert manifest_hash(splits) == manifest_hash(splits)
    assert len(manifest_hash(splits)) == 64
