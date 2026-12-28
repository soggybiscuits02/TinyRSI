# TinyRSI Architecture

> Three planes, five tracked objects, one immutable gate. This document is the normative
> architecture specification for TinyRSI v0. Implementation modules under `src/tinyrsi/` map
> 1:1 to the components below.

---

## 1. Design Principles

1. **Separation of proposal and judgment.** The model proposes; an independent oracle disposes.
   No learned verifier, self-critic, or proposer can promote a checkpoint.
2. **Single-variable interventions.** Each generation executes exactly one operator (context edit,
   task discovery, search-and-distill, SFT, DPO, RLVR arm, or STOP) so gains are attributable.
3. **Reversibility by default.** Every candidate is versioned; rejection = instant rollback to the
   parent checkpoint. Nothing is overwritten in place.
4. **Compute is the budget, not rounds.** All comparisons are at matched *total* GPU-hours
   (generation + verification + training). Round counts are not a meaningful unit.
5. **Horizontal growth over vertical overwrite.** New skills factorize into adapters; the frozen
   base is never mutated by the evolution loop.
6. **External anchor is non-negotiable.** Every weight update contains ≥30% verified external +
   replay data. Synthetic-only updates are rejected by the host controller before training.

---

## 2. The Three Planes

### Plane 3 — Governance & Sealed Verification (immutable to the model)

| Component | Responsibility | Implementation |
|-----------|----------------|----------------|
| Deterministic Oracle | Ground-truth labeling: sandboxed code execution, unit tests, SymPy/math equivalence, structured-output validation | `verification/deterministic_oracle/` |
| 4-Tier Splits | `dev_diag` / `cand_select` / `promo_gate` / `sealed_final` + `anchor` (hashed, versioned manifests) | `evaluation/splits/` |
| Promotion Gate | Paired evaluation on a *fresh* `promo_gate` batch + anchor non-regression + diversity check | `governance/host_controller.py` |
| Provenance Ledger | Every prompt, rollout, seed, checkpoint, decision — append-only | `governance/ledger.sqlite` |
| Rollback | Atomic restore of parent checkpoint + adapter pointer | `governance/rollback.py` |

The host controller runs as a **separate process** from the model runtime. Model-facing code has no
write path to the evaluator, split manifests, or gate thresholds. Harness mutations that touch these
paths are rejected at the API boundary (see `docs/governance.md`).

### Plane 1 — Model Runtime (versioned & modular)

| Component | Responsibility | Implementation |
|-----------|----------------|----------------|
| Frozen Base $\theta_0$ | Immutable 3–4B kernel (default: `Qwen/Qwen3-4B`; alternates: SmolLM3-3B, Gemma-3-4B) | `models/base/` |
| Adapter Archive | Versioned LoRA/DoRA skill modules + context manifests (DGM-style lineage) | `models/adapters/`, `models/archive/` |
| Harness $H_g$ | System prompts, memory store, decoding policies, search parameters, tool schemas | `evolution/context_evolution/` |
| Inference Engine | Budgeted generation: sampling, beam search, repair, adaptive compute, calibration guards | `reasoning/` |
| Registry | Checkpoint hashes, parent pointers, promotion status | `models/registry/` |

### Plane 2 — Evolution Engine (governed operators)

| Operator | What it does | Key modules |
|----------|--------------|-------------|
| `OP_FRONTIER_DISCOVERY` | Absolute Zero-style proposer + ZPD difficulty filter; ARDIV differential task synthesis | `evolution/task_discovery/` |
| `OP_SEARCH_AND_REPAIR` | Counterfactual beam / THROW / CE-SCoRe on-policy repair on frontier tasks | `reasoning/search/`, `evolution/` |
| `OP_ORTHO_TRAIN` | O-LoRA SFT/DPO on verified frontier + replay data | `training/sft_dpo/`, `training/data_curation/` |
| `OP_CONTEXT_EVOLVE` | LSE/GEPA-style prompt & heuristic evolution (bounded harness synthesis) | `evolution/context_evolution/` |
| `OP_RLVR_ARM` | Isolated GRPO / Dr. GRPO / DAPO / GSPO arms (multi-seed) | `training/rlvr/` |
| `OP_CONSOLIDATE_OR_STOP` | Merge non-conflicting adapters, or halt unproductive branches | `evolution/meta_controller/` |

The meta-controller $\pi_g$ (Plane 2, operator `OP_*` selector) is itself a tracked, improvable object —
but it lives *below* Plane 3 and can never modify the gate.

---

## 3. The Five Tracked Objects (per generation $g$)

| Object | Symbol | Contents | Mutable by model? |
|--------|--------|----------|-------------------|
| Weights & Adapters | $\theta_g$ | Base hash + LoRA/DoRA modules + archive lineage | Propose only (via operators) |
| Context & Harness | $H_g$ | Prompts, memory, decoding, search params, tool specs | Propose only (bounded synthesis) |
| Learning Experiences | $\mathcal{E}_g$ | Tasks, traces, failures, corrections + provenance | Append only (oracle-labeled) |
| Improvement Policy | $\pi_g$ | Controller state (bandit counts/values, feature weights) | Updated by gate rewards only |
| Independent Evaluator | $V_{\text{sealed}}$ | Oracle, splits, gate thresholds, anchor suite | **Never** |

---

## 4. Data Flow (one generation)

```
  ┌──────────── DIAGNOSE ────────────┐
  │ evaluate θ_g, H_g on dev_diag    │
  │ + anchor  →  state vector s_g    │
  └────────────────┬─────────────────┘
                   ▼
  ┌──────── META-SELECT ─────────────┐
  │ π_g(s_g) → action a_g ∈ {OP_*}   │  (UCB / contextual bandit)
  └────────────────┬─────────────────┘
                   ▼
  ┌──────── EXECUTE (isolated) ──────┐
  │ candidate (θ', H') + experiences │
  │ + cost C_g  (GPU-minutes)        │
  └────────────────┬─────────────────┘
                   ▼
  ┌──────── VERIFY (Plane 3) ────────┐
  │ oracle labels · paired promo_gate│
  │ anchor check · diversity check   │
  └────────────────┬─────────────────┘
                   ▼
        ┌── PROMOTE ──┐   ┌── ROLLBACK ──┐
        │ θ_{g+1}=θ'  │   │ θ_{g+1}=θ_g  │
        └──────┬──────┘   └──────┬───────┘
               └────────┬────────┘
                        ▼
  ┌──────── META-UPDATE ─────────────┐
  │ π_g ← reward ΔR_promo / C_g      │
  │ ledger append · checkpoint (atomic)│
  └──────────────────────────────────┘
```

Reference implementation of this loop: `scripts/run_generation.py` and
`src/tinyrsi/governance/host_controller.py` (skeleton in v0).

---

## 5. Module Map

```
src/tinyrsi/
├── models/            # base loading (NF4/FP16+SDPA), adapter archive, registry
├── evolution/
│   ├── task_discovery/    # Absolute Zero proposer, ZPD filter, ARDIV synthesis
│   ├── context_evolution/ # LSE tree-guided edits, GEPA/TextGrad prompts
│   └── meta_controller/   # UCB/contextual bandit π_g, operator attribution
├── reasoning/
│   ├── search/            # counterfactual beam, ReST-MCTS*, THROW
│   ├── adaptive_compute/  # difficulty estimator, budget forcing, calibration
│   └── calibration/       # scorer reliability ("more compute can hurt" guard)
├── verification/
│   ├── deterministic_oracle/  # sandbox exec, SymPy, unit tests (UNTRUSTED ISOLATION)
│   ├── learned_verifiers/     # PRM / PRIME / V-STaR critic (advisory only)
│   └── integrity/             # diversity tracker, synthetic-ratio monitor, hack tests
├── training/
│   ├── data_curation/     # replay buffer, external anchor, LESS/dshap selection
│   ├── sft_dpo/           # QLoRA/DoRA SFT + V-STaR preferences + O-LoRA penalty
│   └── rlvr/              # isolated arms: grpo / dr_grpo / dapo / gspo
├── evaluation/
│   ├── splits/            # 4-tier manifest builder + hashing + leakage checks
│   ├── regression/        # immutable foundational capability suite
│   └── stats/             # paired bootstrap CIs, ΔR/GPU-hr curves, ECE
└── governance/          # host_controller, promotion, rollback, ledger
```

---

## 6. Kaggle Execution Topology (v0)

- **GPU 0 (cuda:0):** 4-bit NF4 base + batched inference/rollouts (FP16, SDPA).
- **GPU 1 (cuda:1, when available):** training / embedding isolation; `gc.collect()` +
  `torch.cuda.empty_cache()` between phases to avoid fragmentation.
- **State root:** `/kaggle/working/tinyrsi_state/` — `(adapters/, ledger.json, experiences.jsonl,
  bandit.json)` written atomically (write-temp-then-rename) every generation. Note: the v0 Kaggle
  notebook initializes fresh state at kernel start; cross-session resume requires downloading these
  artifacts and restoring them (auto-resume is not yet implemented).
- **Oracle:** subprocess-isolated execution with timeout + resource limits; never in-process `exec`
  on untrusted candidate code in the training process.

See `docs/kaggle_guide.md` for the full hardware envelope and failure-mode checklist.

---

## 7. Non-Goals (v0)

- No Rust components until profiling justifies them.
- No direct model-authored weight edits (SELFWRITE port) — deferred to E7 as a separate ablation.
- No open-ended / subjective domains in v0 — code execution and exact-answer math only.
- No pretraining from scratch — fine-tune an existing license-compatible checkpoint.
