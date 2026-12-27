# TinyRSI Roadmap

> Phased plan from repo skeleton to cross-family transfer. Each phase has explicit entry/exit
> criteria — no phase starts until the previous phase's gate passes.

---

## Phase 0 — Foundation (v0 skeleton) ✅ *this commit*

- [x] Repository skeleton: configs, `src/tinyrsi/` module map, scripts, tests
- [x] Documentation: architecture, mathematics, proofs, benchmarks, experiments, governance,
      literature map, Kaggle guide, roadmap
- [x] LaTeX litepaper (`paper/main.tex` + `references.bib`)
- [x] Kaggle v0 bootstrap (`notebooks/kaggle_v0_bootstrap.py`)
- [x] License (Apache-2.0), README, pyproject, CI-ready test stubs

**Exit criteria:** Repo imports cleanly (`pip install -e ".[dev]"`, `pytest -q` passes);
bootstrap runs E0 on Kaggle.

---

## Phase 1 — E0–E3 on Kaggle (v0.1) ✅ *complete — documented refutation*

- [x] Run E0 baseline; record anchor + promo pass@1, latency, calibration
- [x] Run 3 governed generations (Fisher frontier + CE-SCoRe + O-LoRA + gate)
- [x] Diagnose via the 4 checkpoints: discovery yield, amortization gain, anchor stability, ΔR/GPU-min
- [x] Tune: thinking-on-demand for repair, replay fraction, $\lambda_{\text{orth}}$, $k$ (4 vs 8)

**Result:** E0 anchor 0.560 / promo 0.745; all 3 generations failed G1 (paired bootstrap CI ≤ 0)
and were rolled back; sealed audit delta = 0.0 (no promoted adapters). Per the exit criteria,
this is a **documented refutation** — see `experiments/e0e3_kaggle_2026-12-24.md`. The governance
gate correctly blocked all unverified candidates; no empirical RSI gain is claimed.

## Phase 1.5 — Signal Calibration (v0.1.5) 🔧 *harness hardened; E0 smoke v10 passed; v2 OOM fixed — v3 validation/relaunch*

- [x] EvalPlus splits (evalplus 0.2.1 pinned): mbppplus (399) + humanevalplus (164) = 563 disjoint tasks
  (dev_diag=200, cand_select=60, anchor=30, promo_gate=170, sealed_final=103 remainder)
- [x] Two-stage asymmetric mining: fast greedy filter → thinking=True k=4 on failures only
- [x] EvalPlus differential oracle against canonical_solution on base+plus inputs
      (lossless JSON codec preserves complex/tuple/set inputs, e.g. Mbpp/124, Mbpp/252, Mbpp/580,
      Mbpp/720; EvalPlus special oracles for `are_equivalent`, `sum_div`, output-not-`None` regex
      tasks; per-task timeout derived from measured canonical runtime; HumanEval/32 `find_zero`
      uses generic comparison because EvalPlus 0.2.1's `_poly` assert rejects the canonical
      solution itself on 5/888 inputs)
- [x] Clean </think> extractor (require_end_think); single-shot training targets only
- [x] Cosine LR (10% warmup, global optimizer steps) + epoch checkpoints; cand_select
      gate skips promo_gate when no epoch strictly beats parent on cand_select
- [x] Notebook + configs + tests updated (`notebooks/kaggle_v0_bootstrap.py`, `configs/base.yaml`)

**Goal:** Achieve ≥1 G1-passing promotion (`ci_low > 0`) on promo_gate without touching
sealed_final, proving the training ratchet transfers compute into pass@1 weights.
**Prerequisite for Phase 2:** need promoted adapters in `archive/` before multi-adapter
routing can be validated.

**E0 Smoke Run (2026-12-24 → 2026-12-25):**
- Kernel: `arshmicrosoft/tinyrsi-v0-phase-1-5-e0-smoke-qwen3-4b` (kernelId 154647103)
- `RUN_GENERATIONS=0` — **v10 completed cleanly:** `verify_all_canonicals` **563/563** (pinned
  manifest `4222cf44…3256b4`), E0 anchor **0.733 (22/30)**, promo batch0 **0.712 (121/170)**,
  model load 49.8 s, 31.5–36.9 tok/s. Failures: 45/49 promo failures `AssertionError`,
  2 `TypeError`, 1 `IndexError`, 1 `RecursionError`; **0 `MissingEntryPoint`**, **0
  `TimeoutError`**, **0 `OracleOutputError`**, 0 empty extracted code. Promo pass@1 is above
  the expected 0.45–0.65 band (not a harness bug); 49/170 failures remain as mining headroom.
- v1–v9 all errored in the Kaggle Python 3.13 image (packaging, complex-in-JSON splits,
  oracle worker exit/parsing, HumanEval+ canonical prefix); fixes are committed and covered
  by tests. v10 is the first complete run; its measured `Mbpp/599` `ref_time_s=31.7 s`
  confirmed the timeout widening (`b722808`) and led to the `RUN_CANONICAL_SELF_TEST` flag
  and error-taxonomy surfacing (`0a7005c`).
- Next: 3-gen kernel `arshmicrosoft/tinyrsi-v0-phase-1-5-e0-e3-qwen3-4b` (kernelId `154835226`)
  launched from `fb9569c` with `RUN_CANONICAL_SELF_TEST=False`; v1 errored in Generation 1 on a
  `generate_batch` tuple-unpack bug in `mine_asymmetric_frontier` (fixed in `af37e47`, 35/35
  tests, mining truncation counters added); **v2 ended `error`** after ~5.12 h during the
  first training backward: gradient checkpointing was silently disabled because the wrapped
  base stayed in eval mode (OOM at `loss.backward()`). v2 had already completed mining
  (19 unique frontier tasks, 171/280 thinking outputs truncated, 0/16 repairs) and parent
  `cand_select` `0.533 (32/60)`; no RSI claim. v3 fixes `peft_model.train()`/GC fail-closed
  guard, 2-GPU mining sharding, per-task early-stop, embedded v10 `ref_time_s` timings,
  Option B thinking-truncation continuation rescue (mining only; 512 tokens @ temp 0.2 on
  truncated Stage B traces), and peak-VRAM telemetry (`peak_cuda_allocated_mb` /
  `peak_cuda_reserved_mb`) (41/41 tests passing); see
  `experiments/e0e3_1p5_smoke_e0.md` for v2 evidence and the wall-clock budget.


## Phase 2 — ARDIV + Multi-Adapter Routing (v0.2)

- [ ] ARDIV brute-force differential task evolution (reference solver + fuzzing + invariants)
- [ ] Dynamic multi-adapter subspace routing (top-$m$ composition at inference)
- [ ] Falsification tests for P2/P3 (O-LoRA retention; ARDIV vs. self-critique)

**Exit criteria:** ARDIV beats self-critique/majority-vote on unseen promo tasks, or is refuted and removed.

---

## Phase 3 — E4 Meta-Controller Benchmark (v0.3)

- [ ] Implement contextual bandit (LinUCB over $s_g$); operator attribution (LESS/dshap-inspired)
- [ ] Benchmark learned vs. best-fixed vs. random at equal GPU-hours, multiple domains
- [ ] Recursion check: does $\pi_{g+1}$ choose better interventions than $\pi_g$?

**Exit criteria:** Learned controller beats best fixed schedule on fresh task families (core contribution),
or the negative result is reported with full curves.

---

## Phase 4 — E5 RLVR Arms + E6 Triadic Archive (v1.0)

- [ ] Isolated GRPO / Dr. GRPO / DAPO / GSPO arms, ≥3 seeds each
- [ ] Proposer/Solver/Critic adapter triad; DGM-style archive branching + consolidation
- [ ] 10+ generation monolithic-vs-modular comparison

**Exit criteria:** Best RLVR arm identified with multi-seed CIs; modular archive delays plateau vs. monolithic.

---

## Phase 5 — E7 Frontier Branches + E8 Transfer (v1.1, research)

- [ ] SEAL-style nested edits; LESS/dshap attribution filtering; bounded 4B SELFWRITE port
- [ ] Cross-family transfer: SmolLM3-3B / Gemma-3-4B at matched budget
- [ ] Full litepaper → conference paper (NeurIPS/ICLR workshop → main track)

**Exit criteria:** Each branch reported as a separate ablation with its own falsification test.

---

## Decision Gates

| Gate | Question | If NO → |
|------|----------|---------|
| G-E3 | Does verified self-training beat unfiltered SFT? | Fix verification/replay before any RL |
| G-E4 | Does the learned controller beat fixed schedules? | Publish negative result; simplify to best fixed policy |
| G-E5 | Does any RLVR arm beat E3/E4 multi-seed? | Drop RLVR; invest in search/distillation |
| G-E6 | Does modular archive beat monolithic over 10+ gens? | Revert to single-adapter O-LoRA |
| G-E8 | Do gains transfer across model families? | Scope claims to the tested family |

> **Governing rule:** a system that keeps changing is not a system that keeps getting better.
> Every gate above exists to tell the difference.
