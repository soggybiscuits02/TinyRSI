"""Governance gate unit tests (G1-G5). No GPU required."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tinyrsi.governance.host_controller import evaluate_gate


def test_gate_promotes_when_all_conditions_met():
    r = evaluate_gate(
        delta_promo=0.05, ci_low=0.01,
        cand_anchor=0.70, parent_anchor=0.70,
        diversity_ok=True, synthetic_ratio=0.5, external_replay_ratio=0.4,
    )
    assert r.promoted is True
    assert r.reasons == []


def test_g1_blocks_promotion_ci_low_nonpositive():
    r = evaluate_gate(
        delta_promo=0.05, ci_low=0.0,
        cand_anchor=0.70, parent_anchor=0.70,
        diversity_ok=True, synthetic_ratio=0.5, external_replay_ratio=0.4,
    )
    assert r.promoted is False
    assert any("G1" in reason for reason in r.reasons)


def test_g2_blocks_anchor_regression():
    r = evaluate_gate(
        delta_promo=0.05, ci_low=0.01,
        cand_anchor=0.60, parent_anchor=0.70,  # drift 0.10 > epsilon 0.04
        diversity_ok=True, synthetic_ratio=0.5, external_replay_ratio=0.4,
    )
    assert r.promoted is False
    assert any("G2" in reason for reason in r.reasons)


def test_g3_blocks_diversity_violation():
    r = evaluate_gate(
        delta_promo=0.05, ci_low=0.01,
        cand_anchor=0.70, parent_anchor=0.70,
        diversity_ok=False, synthetic_ratio=0.5, external_replay_ratio=0.4,
    )
    assert r.promoted is False
    assert any("G3" in reason for reason in r.reasons)


def test_g4_blocks_synthetic_cap_exceeded():
    r = evaluate_gate(
        delta_promo=0.05, ci_low=0.01,
        cand_anchor=0.70, parent_anchor=0.70,
        diversity_ok=True, synthetic_ratio=0.8, external_replay_ratio=0.4,
    )
    assert r.promoted is False
    assert any("G4" in reason for reason in r.reasons)


def test_g5_blocks_external_replay_below_minimum():
    r = evaluate_gate(
        delta_promo=0.05, ci_low=0.01,
        cand_anchor=0.70, parent_anchor=0.70,
        diversity_ok=True, synthetic_ratio=0.5, external_replay_ratio=0.1,
    )
    assert r.promoted is False
    assert any("G5" in reason for reason in r.reasons)


def test_g5_default_external_min_is_0_3():
    # At exactly 0.3 external replay should pass.
    r = evaluate_gate(
        delta_promo=0.05, ci_low=0.01,
        cand_anchor=0.70, parent_anchor=0.70,
        diversity_ok=True, synthetic_ratio=0.5, external_replay_ratio=0.3,
    )
    assert r.promoted is True
