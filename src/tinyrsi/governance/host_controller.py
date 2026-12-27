"""Host controller (Plane 3) — promotion gate + rollback. Runs as a SEPARATE process.

The model runtime has no write path to this module's decisions.
See docs/governance.md §2 (gate conditions G1-G5) and docs/mathematics.md §8.
"""
from __future__ import annotations
from dataclasses import dataclass

@dataclass
class GateResult:
    promoted: bool
    delta_promo: float
    anchor_ok: bool
    reasons: list

def evaluate_gate(delta_promo: float, ci_low: float, cand_anchor: float,
                  parent_anchor: float, diversity_ok: bool = True,
                  synthetic_ratio: float = 0.0, external_replay_ratio: float = 0.0,
                  epsilon_anchor: float = 0.04, synthetic_cap: float = 0.7,
                  external_min: float = 0.3) -> GateResult:
    """Promote iff CI>0 AND anchor non-regression AND diversity AND synthetic cap
    AND external replay minimum (G5). All five governance conditions G1-G5."""
    reasons = []
    if ci_low <= 0:
        reasons.append("G1: CI lower bound <= 0")
    anchor_ok = cand_anchor >= (parent_anchor - epsilon_anchor)
    if not anchor_ok:
        reasons.append("G2: anchor regression beyond epsilon")
    if not diversity_ok:
        reasons.append("G3: diversity floor violated")
    if synthetic_ratio > synthetic_cap:
        reasons.append("G4: synthetic cap exceeded")
    external_ok = external_replay_ratio >= external_min
    if not external_ok:
        reasons.append("G5: external replay below minimum")
    promoted = (ci_low > 0) and anchor_ok and diversity_ok and \
        (synthetic_ratio <= synthetic_cap) and external_ok
    return GateResult(promoted=promoted, delta_promo=delta_promo, anchor_ok=anchor_ok, reasons=reasons)
