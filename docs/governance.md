# TinyRSI Governance & Safety

> The model proposes. The gate disposes. This document defines the rules that keep self-evolution
> honest — and what happens when an attempted "improvement" isn't one.

---

## 1. Non-Negotiable Rules

1. **Never let a 4B self-verifier promote a checkpoint.** Learned verifiers/critics are advisory
   filters for search and data curation only. Promotion requires the deterministic oracle +
   fresh `promo_gate` + anchor non-regression.
2. **Enforce the external anchor.** Every weight update contains ≥30% verified external + replay data.
   The host controller rejects synthetic-only batches *before* training starts.
3. **Multi-seed RL validation.** Never promote an RL-trained policy off a single seed.
4. **Compute-matched comparisons.** Performance is always reported vs. total GPU-hours.
5. **The evaluator is untouchable.** Model-facing code has no write path to the oracle, split manifests,
   gate thresholds, or anchor suite. Harness mutations touching these paths are rejected at the API boundary.

---

## 2. The Promotion Gate (Plane 3)

A candidate checkpoint is promoted **iff all** conditions hold:

| # | Condition | Threshold (v0) | Failure mode it blocks |
|---|-----------|----------------|------------------------|
| G1 | Paired bootstrap 95% CI lower bound of $\Delta R_{\text{promo}} > 0$ | $> 0$ | Noise-driven false promotion |
| G2 | Anchor non-regression: $R_{\text{anchor}}(\text{cand}) \ge R_{\text{anchor}}(\text{parent}) - \epsilon$ | $\epsilon = 0.04$ | Catastrophic forgetting |
| G3 | Diversity floor: $\text{Diversity}(\mathcal{E}_g) \ge \tau_{\text{div}}$ | Tracked per gen | Mode collapse (MAD) |
| G4 | Synthetic cap: synthetic ratio $\le \rho_{\max}$ | $\rho_{\max} = 0.7$ | Self-consuming collapse |
| G5 | External anchor present: external+replay ratio $\ge 0.3$ | $\ge 0.3$ | Autophagy / tail loss |

Otherwise: **rollback** to the parent checkpoint (atomic pointer restore), log the rejection with
reason codes, and feed a negative reward to the meta-controller.

**Gate query discipline:** exactly one query per candidate, on a fresh rotating `promo_gate` batch.
Repeated querying of the same batch is treated as leakage and fails audit.

---

## 3. Rollback & Versioning

- Every candidate is an immutable, content-addressed artifact (checkpoint hash + adapter hash +
  harness version + data manifest hash).
- The "current best" is a single pointer (`registry/current.json`). Promotion = pointer move.
  Rollback = pointer move back. Nothing is ever overwritten in place.
- Ledger (`ledger.sqlite` / `ledger.json`) is append-only: generations, decisions, reason codes,
  seeds, costs, and artifact hashes. Rejections are first-class records, not deletions.

---

## 4. Anti-Collapse Safeguards (from the failure literature)

| Failure mode | Literature signal | TinyRSI safeguard |
|--------------|-------------------|-------------------|
| **Model collapse** (Curse of Recursion) | Training only on generated data loses distribution tails | Permanent external anchor; synthetic cap $\rho_{\max}$; diversity floor |
| **Model autophagy / MAD** | Quality + diversity decay in self-consuming loops without fresh data | Behavioral diversity tracking (distinct-$n$, embedding dispersion, pass@$k$ tail); replay buffer |
| **Reward hacking** | Optimizing an imperfect reward ≠ getting better | Deterministic oracle + sealed gate; learned verifiers advisory only; multi-evaluator checks |
| **Catastrophic forgetting** | Sequential updates overwrite prior skills | O-LoRA orthogonal penalty; adapter archive (no monolithic overwrite); anchor gate G2 |
| **Verifier exploitation** | Weak self-verifiers misjudge corrections | ARDIV differential verification; human-anchored references; untouched promo_gate |
| **Length hacking (RLVR)** | Longer ≠ better under naive GRPO | Dr. GRPO arm as length-bias control; length-normalized reporting |

---

## 5. Provenance & Audit

Every experience in $\mathcal{E}_g$ records: generating model/adapter version, prompt, seed,
oracle verdict, and (for repairs) the failing trace + counterexample. Every generation records:
diagnostics $s_g$, selected action $a_g$, cost $C_g$, gate outcome, and controller update.
The `sealed_final` audit (opened once, at run end) verifies that promoted gains replicate —
if they don't, the gate is deemed leaky and the run's claims are withdrawn (Proposition P6).

---

## 6. What the Model Can and Cannot Do

| Model / evolution engine MAY | Model / evolution engine MUST NEVER |
|------------------------------|-------------------------------------|
| Propose tasks, prompts, harness configs, training data | Read `promo_gate` / `sealed_final` contents |
| Generate candidates, repairs, adapter configs | Modify oracle, splits, gate thresholds, anchor suite |
| Mutate prompt templates & search parameters (bounded) | Promote its own checkpoints |
| Request promotion (triggers gate evaluation) | Query the gate repeatedly to fish for a pass |
| Learn from oracle-labeled outcomes | Train on self-labeled (unverified) data as ground truth |

Enforcement is architectural (separate processes, no write paths), not merely procedural.

---

## 7. Incident Response

- **Gate anomaly** (sudden pass-rate jump on promo but not sealed): freeze promotions, audit for leakage,
  rotate promo batches, re-baseline.
- **Anchor collapse** (drift > $\epsilon$ twice consecutively): halt weight updates; revert to last
  stable adapter; increase replay fraction; investigate before resuming.
- **Diversity collapse** (distinct-$n$ below floor): halt synthetic ingestion; inject external data;
  re-run discovery with higher novelty weight.
- **Oracle compromise** (sandbox escape / timeout abuse): kill worker pool, rotate sandbox, discard
  affected generation's labels, re-verify from scratch.
