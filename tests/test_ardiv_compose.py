"""Tests for the Tier 0 ARDIV-Compose reference implementation (CPU, no GPU)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from tinyrsi.ardiv_compose import (
    DEV_FAMILIES,
    FAMILY_OF_TEMPLATE,
    SEALED_FAMILIES,
    build_manifest,
    generate_sealed_transfer,
    generate_train_dev_audit,
    manifest_sha256,
    verify_candidate,
)
from tinyrsi.ardiv_compose.dsl import solve_with, ALL_TEMPLATES
from tinyrsi.ardiv_compose.generator import SIGNATURE, ENTRY_POINT


# ---------------------------------------------------------------------------
# Determinism & family locks
# ---------------------------------------------------------------------------

def test_generation_is_deterministic():
    a = generate_train_dev_audit(train_count=20, dev_count=10, audit_count=10)
    b = generate_train_dev_audit(train_count=20, dev_count=10, audit_count=10)
    for split in ("compose_train", "compose_dev", "compose_audit"):
        assert [t.task_id for t in a[split]] == [t.task_id for t in b[split]]
        for ta, tb in zip(a[split], b[split]):
            assert ta.reference_code == tb.reference_code
            assert ta.public_tests == tb.public_tests
            assert ta.hidden_tests == tb.hidden_tests


def test_dev_family_lock():
    data = generate_train_dev_audit(train_count=50, dev_count=30, audit_count=30)
    for split in ("compose_train", "compose_dev", "compose_audit"):
        families = {t.family for t in data[split]}
        assert families <= DEV_FAMILIES, f"{split} leaked sealed families: {families}"
        for t in data[split]:
            assert t.family == FAMILY_OF_TEMPLATE[t.template_id]


def test_sealed_family_lock():
    sealed = generate_sealed_transfer(count_per_family=5, scale_tag="v1")
    families = {t.family for t in sealed}
    assert families <= SEALED_FAMILIES, f"sealed leaked dev families: {families}"
    assert len(families) == len(SEALED_FAMILIES), "not all sealed families represented"


def test_no_duplicate_canonical_hashes():
    data = generate_train_dev_audit(train_count=100, dev_count=40, audit_count=40)
    for split in ("compose_train", "compose_dev", "compose_audit"):
        hashes = [t.canonical_hash for t in data[split]]
        assert len(hashes) == len(set(hashes)), f"duplicate canonical hashes in {split}"


# ---------------------------------------------------------------------------
# Reference correctness
# ---------------------------------------------------------------------------

def test_reference_passes_its_own_public_tests():
    data = generate_train_dev_audit(train_count=10, dev_count=5, audit_count=5)
    for split in ("compose_train", "compose_dev", "compose_audit"):
        for t in data[split]:
            code = t.reference_code
            entry = t.entry_point
            # Build a call for each public test and assert.
            for test in t.public_tests:
                # json.dumps emits literals valid in both JSON and Python.
                src = (
                    code
                    + "\n"
                    + f"_out = {entry}({json.dumps(test['input'])}); "
                    f"_exp = {json.dumps(test['expected'])}; "
                    f"assert _out == _exp, (_out, _exp)\n"
                )
                exec(compile(src, "<test>", "exec"), {})


def test_reference_passes_hidden_tests_via_oracle():
    data = generate_train_dev_audit(train_count=5, dev_count=3, audit_count=3)
    for split in ("compose_train", "compose_dev", "compose_audit"):
        for t in data[split]:
            verdict = verify_candidate(
                t.reference_code,
                t.prompt_view() | {"hidden_tests": t.hidden_tests},
                template_id=t.template_id,
                seed=t.seed,
                size=t.size,
            )
            assert verdict["ok"], f"{t.task_id}: {verdict['verdict']} {verdict['failures']}"


# ---------------------------------------------------------------------------
# Candidate verification: pass/fail discrimination
# ---------------------------------------------------------------------------

def test_correct_candidate_passes():
    data = generate_train_dev_audit(train_count=3, dev_count=2, audit_count=2)
    for split in ("compose_train", "compose_dev"):
        for t in data[split]:
            view = t.prompt_view()
            verdict = verify_candidate(
                t.reference_code,
                view | {"hidden_tests": t.hidden_tests},
                template_id=t.template_id,
                seed=t.seed,
                size=t.size,
            )
            assert verdict["ok"], verdict["verdict"]
            assert verdict["extract_ok"]
            assert verdict["public_ok"]
            assert verdict["hidden_ok"]
            assert verdict["differential_ok"]


def test_wrong_candidate_fails():
    data = generate_train_dev_audit(train_count=3, dev_count=2, audit_count=2)
    for split in ("compose_train", "compose_dev"):
        for t in data[split]:
            view = t.prompt_view()
            # A wrong candidate: return a constant.
            wrong = f"def {ENTRY_POINT}(data):\n    return 0\n"
            verdict = verify_candidate(
                wrong,
                view | {"hidden_tests": t.hidden_tests},
                template_id=t.template_id,
                seed=t.seed,
                size=t.size,
            )
            assert not verdict["ok"], f"{t.task_id} should fail but passed: {verdict['verdict']}"


def test_extraction_failure():
    # No fenced block: the extractor falls back to returning the raw text, which
    # will not define `solve`, so verification must still fail.
    verdict = verify_candidate("hello world, no code here", {"entry_point": ENTRY_POINT, "public_tests": [], "hidden_tests": []})
    assert not verdict["ok"]


# ---------------------------------------------------------------------------
# Manifest hashing
# ---------------------------------------------------------------------------

def test_manifest_is_deterministic_and_hashable():
    data = generate_train_dev_audit(train_count=10, dev_count=5, audit_count=5)
    manifest = build_manifest(data["compose_train"])
    d1 = manifest_sha256(manifest)
    manifest2 = build_manifest(data["compose_train"])
    d2 = manifest_sha256(manifest2)
    assert d1 == d2
    assert len(d1) == 64
    assert manifest["num_tasks"] == 10
    assert manifest["schema"] == "ardiv_compose_manifest_v1"


def test_manifest_changes_when_tasks_change():
    a = build_manifest(generate_train_dev_audit(train_count=5, dev_count=0, audit_count=0)["compose_train"])
    b = build_manifest(generate_train_dev_audit(train_count=6, dev_count=0, audit_count=0)["compose_train"])
    assert manifest_sha256(a) != manifest_sha256(b)


# ---------------------------------------------------------------------------
# Alpha-renaming
# ---------------------------------------------------------------------------

def test_alpha_rename_preserves_entry_point_and_semantics():
    from tinyrsi.ardiv_compose.rename import alpha_rename_source
    import random

    source = "def solve(data):\n    total = 0\n    for x in data:\n        total = total + x\n    return total\n"
    rng1 = random.Random(1)
    rng2 = random.Random(2)
    a = alpha_rename_source(source, rng1, keep={"solve"})
    b = alpha_rename_source(source, rng2, keep={"solve"})
    assert "def solve(" in a and "def solve(" in b
    assert a != b  # different seeds -> different names
    # Semantics preserved: both sum the input.
    ns_a, ns_b = {}, {}
    exec(compile(a, "<a>", "exec"), ns_a)
    exec(compile(b, "<b>", "exec"), ns_b)
    assert ns_a["solve"]([1, 2, 3]) == 6
    assert ns_b["solve"]([1, 2, 3]) == 6


# ---------------------------------------------------------------------------
# Prompt view excludes hidden info
# ---------------------------------------------------------------------------

def test_prompt_view_excludes_hidden_fields():
    data = generate_train_dev_audit(train_count=5, dev_count=3, audit_count=3)
    for split in ("compose_train", "compose_dev", "compose_audit"):
        for t in data[split]:
            view = t.prompt_view()
            assert "reference_code" not in view
            assert "hidden_tests" not in view
            assert "family" not in view
            assert "structural_tags" not in view
            assert view["signature"] == SIGNATURE
            assert view["entry_point"] == ENTRY_POINT
            assert "spec" in view
            assert "public_tests" in view


# ---------------------------------------------------------------------------
# DSL reference implementations produce JSON-serializable outputs
# ---------------------------------------------------------------------------

def test_all_references_json_serializable():
    rng = __import__("random").Random(0)
    for template_id, impl in ALL_TEMPLATES.items():
        fn, gen, _, _ = impl
        for size in (4, 10):
            data = gen(rng, size)
            out = fn(data)
            json.dumps(out)  # must not raise


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
