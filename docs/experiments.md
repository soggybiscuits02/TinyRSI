# TinyRSI Experiment Matrix (E0–E8)

> Strict single-variable escalation. Each stage must beat the previous at **matched total compute**
> before unlocking the next level of complexity. No stage is skipped; no mechanisms are stacked blindly.

---

## Stage Definitions

### E0 — Frozen Baseline
- **Question:** What is the unmodified 4B model's capability?
- **Procedure:** Evaluate frozen base on `anchor` + `promo_gate` (greedy pass@1, pass@$k$, latency,
  tokens, calibration). Verify zero-leakage harness + split hashes.
- **Pass criteria:** Reproducible baseline numbers + verified harness. *No training.*
- **Script:** `python scripts/run_e0.py --config configs/base.yaml`

### E1 — Inference-Only Baseline
- **Question:** How much improvement is available *without* weight updates?
- **Arms:** (a) greedy, (b) pass@$k$ majority vote, (c) self-correction (SCoRe-style prompting),
  (d) counterfactual-context beam search, (e) THROW (selective BoN + beam), (f) LSE-style context evolution.
- **Pass criteria:** Positive $\Delta R$ over matched-token majority vote; scorer calibration (ECE)
  reported; "more compute can hurt" check (does wider search ever *reduce* accuracy?).

### E2 — Grounded Task Discovery
- **Question:** Can an Absolute Zero-style proposer generate executable, ZPD-calibrated tasks?
- **Procedure:** Proposer generates tasks → oracle validity check → solver pass-rate calibration.
- **Pass criteria:** Task validity rate >85%; solver pass rate in 20–80% band (non-trivial, learnable).
- **Note:** The executor is a *fixed* source of verification — task generation is not self-validating.

### E3 — Verified Self-Training + Ratchet ⭐ (v0 core)
- **Question:** Does verified SFT + V-STaR/SCoRe + replay beat equal-sized unfiltered synthetic SFT?
- **Arms:** (a) unfiltered synthetic SFT (control), (b) verified-only SFT, (c) verified + replay (≥30%),
  (d) + CE-SCoRe repair traces, (e) + O-LoRA orthogonal penalty.
- **Pass criteria:** Statistically significant `promo_gate` gain (paired CI $>0$), zero anchor regression.
- **This is the Kaggle v0 target** (`notebooks/kaggle_v0_bootstrap.py`).

### E4 — The Meta-Controller ⭐ (core contribution)
- **Question:** Does learned $\pi_g$ over {search, context_edit, task_gen+SFT, stop} beat the best
  fixed schedules and random bandit at equal GPU-hours?
- **Arms:** fixed round-robin, best-fixed (oracle-tuned), random, UCB bandit, contextual bandit (LinUCB).
- **Pass criteria:** Higher score-vs-GPU-hours AUC across *fresh* task families (not just dev distribution).
- **Recursion check:** Does controller generation $g{+}1$ select more useful interventions than $g$?
  Measured separately from solver improvement.

### E5 — RLVR Arms
- **Question:** Which isolated RL recipe works best at 4B under TinyRSI's budget?
- **Arms (separate, never merged):** GRPO, Dr. GRPO (length-bias ablation), DAPO, GSPO.
- **Pass criteria:** Consistent gain over E3/E4 across ≥3 seeds; no length hacking; reward calibration reported.
- **Rule:** Add RLVR only once E2 task validity and reward reliability are established.

### E6 — Triadic & Modular Archive
- **Question:** Do specialized Proposer/Critic adapters + DGM-style branching delay the 4B plateau?
- **Procedure:** Split base into Proposer / Solver / Critic LoRA roles (co-evolved under oracle);
  archive branching + consolidation via adapter merging / multi-task replay.
- **Pass criteria:** Outperforms monolithic overwrite across 10+ generations on anchor retention + promo gain.

### E7 — Frontier Branches (research, separate ablations)
- SEAL-style nested edit policies; LESS/dshap data-attribution filtering; bounded 4B SELFWRITE
  weight-edit port (reported SELFWRITE results are at 27B — a 4B port is original experimental work).
- **Rule:** Each is a separate publishable ablation, never mixed blindly into the main loop.

### E8 — Cross-Family Transfer
- **Question:** Do methods + controller transfer to a second model family?
- **Procedure:** Repeat E3–E4 on SmolLM3-3B and/or Gemma-3-4B at matched budget.
- **Pass criteria:** Gains persist across families (not checkpoint-specific artifacts).

---

## Ablation Registry (mechanism → falsification test)

| Mechanism | Ablation | Refutes if… |
|-----------|----------|-------------|
| B1 ARDIV | ARDIV+repair vs. majority vote vs. 4B self-critique | Self-critique ≥ ARDIV on unseen promo tasks |
| B2 O-LoRA | O-LoRA vs. sequential QLoRA, 10 skills | Anchor retention ≈ QLoRA |
| B3 Fisher+CE-SCoRe | Fisher-filtered vs. uniform; repair vs. no-repair | Uniform ≥ Fisher at matched compute |
| B4 Meta-controller | Learned vs. best-fixed vs. random | Fixed ≥ learned at equal GPU-hours |
| Replay anchor | With vs. without ≥30% replay | Drift identical across ablations |
| Harness evolution | Evolved vs. frozen harness at matched tokens | Evolved ≤ frozen |

---

## Statistics Protocol

- **Paired bootstrap** (10k resamples) for all $\Delta R$ claims; report 95% CIs.
- **Multi-seed:** ≥3 seeds for any training claim; ≥5 for RLVR finalists.
- **Multiple comparisons:** when sweeping operators/hyperparameters, correct or pre-register the primary comparison.
- **Pre-registration (lightweight):** before each stage, record the hypothesis, pass criteria, and
  primary metric in `experiments/<stage>/README.md` + ledger. No HARKing.

---

## Compute Budgeting (Kaggle)

| Resource | Limit | TinyRSI policy |
|----------|-------|----------------|
| Session | 9–12 h | Atomic checkpoints every generation; resumable |
| Weekly GPU | 30 GPU-hours | E0–E3 pilot ≈ 2–4 GPU-h; E4 benchmark ≈ 6–10 GPU-h |
| VRAM | 16 GB/GPU | NF4 base (~2.6 GB) + FP16/SDPA; dual-GPU split for train/infer isolation |

Always report **total** GPU-hours (gen + verify + train + eval). See `docs/kaggle_guide.md`.
