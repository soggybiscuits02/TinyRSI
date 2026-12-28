# Changelog
## 0.0.13 — Phase 1.5b 1-gen verification complete (`1p5b_verify1`, terminal `complete`) + forensics
- **1p5b_verify1 run (kernel v4, commit `a59e2de`, `RUN_GENERATIONS=1`, N=170 promo_gate): terminal `complete`. No promotion.**
  - **G1 FAIL:** Δ = 0.0, CI [−0.0412, +0.0412] — exact tie 121/170 → 121/170 masking **+7 wins / −7 losses** representational churn. N=170 had sufficient power (CI width ±0.0412); null result is real.
  - **G2 FAIL:** anchor 0.7333 → 0.6667 (−0.0666, ε=0.04). `drift_history` [0.0924, 0.3495, 0.4112] — λ_base=0.01 insufficient. HumanEval/100 regressed in both v3 Gen 1 and 1.5b Gen 1 (systematic).
  - **G3/G4/G5 pass** on paper; G5 human-only ratio 0.1809 (17/94) would fail — G5 accounting governance fix needed.
  - Stage C: 1/35 repaired, **0 truncated** (non-thinking fix confirmed). n_encoded=94 (37 synth + 57 replay).
- **Format clash confirmed:** `think_amortized`/`repair_amortized` targets carry full docstrings; `on_policy_fast_replay` targets are raw code — SFT on mixed formats causes logit churn.
- **Cache:** `mined_gen1.jsonl` has no $y^-$ stored; greedy $y^-$ on the 37 mined prompts takes <30s on T4. AST docstring normalization verified safe locally on all 166 entries.
- **Zero-GPU forensics completed** (flip matrix, anchor overlap vs v3, format mismatch, AST normalization) — documented in `docs/breakthroughs.md` §14.
- **Recommended path:** cached `DPO + KL-Replay` arm (~25 min on Kaggle) with format normalization, strict G5, λ_base=0.05–0.1, LR=2e-5. Pre-committed exit rule: if G2 preserved but Δ≈0.0, stop EvalPlus raw-code tuning; test ratchet on `ARDIV-Compose` or concise plan distillation.

## 0.0.12 — Breakthroughs treatise (PhD-level documentation) + notation/rigor fixes
- Rewrote `docs/breakthroughs.md` as a self-contained, publication-grade treatise: epistemic-status
  legend and claim ledger; formal state/objective/gate setting; deep treatments of B1 (ARDIV
  conditional soundness, reliability bound, VMAC traps), B2 (corrected Proposition P2′: exact
  row-space orthogonality ⇒ exact weight-update orthogonality, Cauchy–Schwarz soft bound, trace
  identity memory derivation), B3 (Bernoulli Fisher geometry, REINFORCE variance, finite-$K$
  plug-in bias, early-stop $\hat p$ bias derivation), B4 (UCB regret limits, reward-scale audit,
  single-arm 1.5b caveat); gate power analysis with v3 exact paired-binomial count validation;
  Phase 1 → Phase 1.5 v3 negative results and mechanism-attribution discipline; governance as
  applied epistemology; threats to validity; glossary; appendices (artifacts, architectural flaws
  A1–A9, verification tables, claim→test map).
- Fixed notation/rigor drift: `docs/proofs.md` P1 Fisher-info wording (natural parameter vs mean
  parameter), P2 corrected to P2′ (row-space ↔ weight-space orthogonality, first-order loss caveat),
  P4/P6 empirical/power notes; `docs/mathematics.md` §3 and gate §8 (G4/G5 added); `README.md` B2
  formula and O-LoRA row-space statement; checkpoint/resume caveat (`README.md`, `docs/architecture.md`);
  `paper/main.tex` O-LoRA formula, Fisher wording, P2 proposition; `olora.py` docstring.
- Documentation only (plus docstring): no training-code changes; 83/83 tests remain expected passing.

## 0.0.11 — Full v3 triage (no promotion) + Phase 1.5b remediation (drift control, gate power, non-thinking repair, mine cache)
- **Full v3 run (`RUN_GENERATIONS=3`, kernelId 154835226) hit the Kaggle 12 h session cap (`cancelAcknowledged`) during Gen 3, after Gen 2 completed.** No generation promoted; no RSI claim. Both completed generations passed G3/G4/G5 and failed G1/G2:
  - Gen 1 (`FISHER_REPAIR_OLORA`, k=4): promo batch0 N=43, parent 31/43 (0.721) → cand 34/43 (0.791), delta `+0.0698`, 95% CI `[-0.0465, +0.1860]` → G1 fail; anchor 0.733→0.667 → G2 fail. Training loss 0.443→0.182→0.126 on 53 examples (36 synth + 17 replay), `mine=198.6 min`, `train=17.2 min`, `gate=8.3 min`; peak reserved 6,226.4 MB. Stage C repair 0/35 (35/35 truncated); Option B rescue 20/119 wins. `cand_select` 0.533→0.567 (+2/60, epoch 2).
  - Gen 2 (`DEEP_K8_REPAIR_OLORA`, k=8): promo batch1 N=42, parent 32/42 (0.762) → cand 28/42 (0.667), delta `-0.0952`, 95% CI `[-0.2143, 0.0]` → G1 fail; anchor 0.733→0.600 → G2 fail. Loss 0.660→0.262→0.188 on 51 examples (35 synth + 16 replay), `mine=359.9 min` (~6 h), `train=19.0 min`, `gate=8.4 min`; peak reserved 5,196.7 MB. Stage C repair 0/36 (36/36 truncated); rescue 21/250 wins. `cand_select` 0.533→0.550 (+1/60, epoch 1).
- **Four diagnostics:** (1) `lam_orth` is identically 0 in Gen 1 because `archive_dirs == []`; anchor regression came from overfitting ~52 examples at LR 1.5e-4 / weight_decay 0.01 with only human-canonical replay (distribution shift vs Qwen3-4B's own greedy distribution). (2) Slicing 170 promo tasks across E0 + 3 gens re-created N≈43 batches, so a +7.0% delta still had `ci_low < 0`. (3) Stage C never ran Option B rescue and truncated 71/71 because it asked for `enable_thinking=True`; k=8 also doubled mining time for no gain. (4) `cand_select` +1–2 tasks on N=60 was epoch-max noise.
- **Phase 1.5b fixes in `notebooks/kaggle_v0_bootstrap.py`:**
  - **Fix 1 (G2 drift control):** Stage A captures verified greedy solutions as on-policy replay (`source="on_policy_fast_replay"`), mixed with canonical external replay via `assemble_training_batch` (`n_replay = external (ceil(0.45*n_synth), min 3) + up to 40 on-policy`; G4/G5 enforced; `human_external_ratio` reported separately). Training LR `5e-5`, `WEIGHT_DECAY=0.1`, `LAM_BASE=0.01` with `lora_base_drift(peft_model)` computing `sum ||B A||_F^2` via `tr((B^T B)(A A^T))` (O(r²) memory; never materializes ΔW). `cand_select` split 40 select / 20 retention; epoch selection maximizes `select_pass@1 − max(0, parent_retention − retention)` via `_epoch_selection_score`; gate pass still requires full-60 `cand_select` > parent.
  - **Fix 2 (G1 power):** E0 no longer evaluates/consumes a `promo_gate` batch (E0 = anchor + cand_select; parent-vs-candidate gate is paired on the same batch). Manifest partitions `promo_gate` into `max(1, RUN_GENERATIONS)` batches; default `RUN_GENERATIONS=2` → 85/85, 1-generation verification → one 170-task batch; gate batch index is `gen-1`.
  - **Fix 3 (Stage C repair + runtime):** repair uses `enable_thinking=False`, `MAX_NEW_TOKENS_REPAIR=768`, `TEMPERATURE_REPAIR=0.4`; `ACTIONS=["FISHER_REPAIR_OLORA"]` (k=4 only; k=8 retired).
  - **Fix 4 (velocity):** `save_mine_cache` / `load_mine_cache` persist `{ROOT}/cache/mined_gen{gen}.jsonl` + `.meta.json` (synth + on-policy replay + stats), validated by `k_rollouts` and manifest SHA; `/kaggle/input/tinyrsi-mine-cache` fallback; `TINYRSI_REUSE_MINE_CACHE=0` disables. Ledger adds `n_external_replay`, `n_on_policy_replay`, `human_external_ratio`, `mine_cache_source`, `train_task_loss_history`, `train_drift_history`.
- Tests: **83/83 passing** (`python -m pytest`); notebook rebuilt (9 cells). Added tests for on-policy replay capture, trace-form base drift + gradient, retention-aware epoch scoring, G4/G5 mix assembly, mine-cache roundtrip/validation, promo batch sizing per generation.
- Docs: `docs/breakthroughs.md` status updated; `experiments/e0e3_1p5_smoke_e0.md` records full v3 outcome + Phase 1.5b; `docs/experiments_ttac.md` remains deferred.

## 0.0.10 — Docs polish + architectural flaw fixes (CPU-side, while full v3 runs)
- Fixed `training/sft_dpo/olora.py` completion-loss masking: skip examples where truncation removes every completion token (`len(f_ids) <= len(p_ids)`) instead of zeroing their entire loss; matches the canonical notebook cell (already correct). Now consistent with `notebooks/kaggle_v0_bootstrap.py` lines 1965-1966.
- Reconciled O-LoRA orthogonality formula across `olora.py`, `docs/mathematics.md` §6, and `docs/proofs.md` P2: row-space / input-subspace orthogonality $\|A_i A_k^\top\|_F^2$ ($O(r^2)$, matches the implemented penalty) replaces the previously documented column-space $\|A_i^\top A_k\|_F^2$ ($O(d^2)$) that did not match the code. Clarified P2 as a first-order reduction claim, not a no-forgetting guarantee.
- Added G5 enforcement to `governance/host_controller.py` `evaluate_gate()`: new `external_replay_ratio` and `external_min=0.3` parameters; gate now enforces all five G1–G5 conditions (previously G5 was documented but never checked).
- Added `tests/test_host_controller.py` (G1–G5, 5 tests) and `tests/test_olora_orthogonality.py` (row-space orthogonality, 4 tests). Full suite: **77/77 passing**.
- Polished `docs/breakthroughs.md`: updated status lines (Tier 0 ARDIV-Compose reference complete, diagnostic peak VRAM 8,361 MB < 15.64 GB T4, full v3 pushed v3 awaiting terminal), appended architectural-flaws appendix (A1–A3 with fixes), added TTAC to the mechanism→stage mapping table.
- Drafted `docs/research_thesis.md` and `docs/experiments_ardiv_compose.md` (VMAC thesis + Trap 1/2/3 pre-registration; committed as draft for review).
- Added `src/tinyrsi/ttac_sim/` (test-time adaptation simulation harness; 11 tests) and `src/tinyrsi/ardiv_compose/` (Tier 0 reference implementation; 14 tests).

## 0.0.9 — Option B thinking-truncation rescue and peak-VRAM telemetry
- Added a **mining-only** Stage B truncation rescue (Option B, budget-forcing continuation) for thinking rollouts that exhaust `MAX_NEW_TOKENS_THINK=2048` without a closing think tag:
  - Keeps the already-computed reasoning tokens, appends `THINK_CONTINUATION_SUFFIX` (`"\n\nWait, I have enough analysis. Let me write the final solution now.\n</think>\n\n```python\n"`), and samples one short continuation (`THINK_CONTINUATION_MAX_NEW_TOKENS=512`, `THINK_CONTINUATION_TEMPERATURE=0.2`) through the same 2-GPU sharded generation path.
  - `_generate_formatted_batch` is now the shared generation core; `generate_continuation_batch` bypasses the chat template and uses `max_length=None` so the appended suffix is never truncated off the left. `generate_prompts_sharded(..., raw_prompts=True)` shards full continuation prompts across replicas.
  - Stats add `think_rescue_attempts`, `think_rescue_codes`, `think_rescue_wins`; `truncated_think` counts rollouts whose initial extraction is empty and raw output lacks the closing tag. Rescued code is verified by the same oracle and, on a win, enters the frontier / early-stop / `p_hat` accounting like any other rollout.
  - Eval splits, prompts, and promotion gates are untouched; Option A (concise prompt constraint) was not used because it would alter reasoning quality for every Stage B rollout, whereas Option B only spends ~512 extra tokens on otherwise-discarded traces.
- Added peak-VRAM telemetry to `train_orthogonal_lora`: `cuda_peak_mem_mb()`, `torch.cuda.reset_peak_memory_stats(0)` at the start of each epoch (so prior-epoch `cand_select` eval peaks do not contaminate the watermark), per-epoch peak print, and max training `peak_cuda_allocated_mb` / `peak_cuda_reserved_mb` in `train_info`/`gen*_train_info.json`.
- Tests: **41/41 passing** (`python -m pytest -q`), notebook rebuilt (9 cells). Added regression tests for rescue continuation success/failure accounting, suffix extraction, raw (chat-template-bypassing) sharded continuation, and peak-memory telemetry invariants.

## 0.0.8 — Full-run v2 OOM diagnosed; v3 training/sharding/timing fixes
- Full-run v2 (`arshmicrosoft/tinyrsi-v0-phase-1-5-e0-e3-qwen3-4b`, kernelId 154835226, version 2) ended `error` after ~5.12 h:
  - Completed: E0 anchor **0.733 (22/30)**, promo batch0 **0.698 (30/43)**; Gen1 `FISHER_REPAIR_OLORA`; Stage A `130/200` solved (`778.9 s`); Stage B 4 rollouts × 70 failed tasks (`15,906.8 s` ≈ 265 min) solved `11,12,13,13` per rollout → **19 unique frontier** tasks; **`truncated_think=171/280` (61.1%)**; Stage C repair `0/16` (`15/16` truncated); total mining **281.58 min**. Training batch synth=19, replay=9 (`0.679/0.321/1.000`). Parent `cand_select` **0.533 (32/60)** (`AssertionError: 23, TimeoutError: 3, IndexError: 2`); 3 old 300 s timeouts cost ~900 s.
  - Failed at first `loss.backward()` in `train_orthogonal_lora`: `OutOfMemoryError` allocating 434 MiB with **13.73 GiB PyTorch allocated / 14.18 GiB process use**. No ledger/run_summary/sealed_audit/per-gen artifacts were written; no RSI claim.
  - **Root cause:** `load_base_model()` returns the model in `.eval()`. Transformers 4.57.6 `GradientCheckpointingLayer.__call__` only checkpoints when `self.gradient_checkpointing and self.training`. `PeftModel` wrapper is in train mode, but the wrapped base/decoder layers remained eval, silently disabling gradient checkpointing and retaining all activations. PEFT `prepare_model_for_kbit_training()` does not call `.train()`.
- **v3 fixes:** call `peft_model.train()` after `get_peft_model()`, verify gradient-checkpointing layers exist and are training (fail closed), use `gradient_checkpointing_kwargs={"use_reentrant": False}` (removed invalid `activation_checkpointing_kwargs` fallback and manual `enable_input_require_grads`), delete per-step output/loss references, `zero_grad(set_to_none=True)`, delete per-epoch optimizer before `cand_select` eval. Multi-GPU mining: `load_base_model(device_idx)` / `load_adapter_model(device_idx, adapter_dir)`, `generate_prompts_sharded` splits contiguous prompt chunks across one replica per visible GPU with per-model CUDA contexts, lock-guarded tokenizer access, and preserved output order; mining loads all visible GPUs and clears them with `clear_cuda_cache()`. Stage B early-stops tasks after first verified win and stops at `target_examples`; `stage_b_rollouts` counts actual sampled task-rollouts; `p_hat` uses trials actually run. Embedded all **563** measured v10 Kaggle `ref_time_s` values (`REF_TIME_S_BY_TASK`, min 0.0511 s, max 31.7472 s) applied even with `RUN_CANONICAL_SELF_TEST=False`; computed per-task timeouts 3–96.74 s (8 tasks >10 s) replace old 300 s defaults. Added memory helpers `clear_cuda_cache()`/`cuda_mem_mb()`.
- Tests: **38/38 passing** (`python -m pytest -q`), notebook rebuilt (9 cells). Added regression tests for embedded timings, 2-GPU sharding order, training GC invariants, and updated early-stop mining semantics. Docs updated in `experiments/e0e3_1p5_smoke_e0.md` and `docs/roadmap.md`.

## 0.0.7 — Phase 1.5 E0 smoke v10 passed; 3-generation run prepared
- Kaggle smoke v10 (`arshmicrosoft/tinyrsi-v0-phase-1-5-e0-smoke-qwen3-4b`, kernelId 154647103) completed `status=complete`:
  `verify_all_canonicals` **563/563** with pinned manifest `4222cf44…3256b4`; E0 anchor **0.733 (22/30)**, promo batch0 **0.712 (121/170)**; load 49.8 s, 2653.2 MB CUDA allocated / 4087.3 MB reserved, 31.5–36.9 tok/s
- Four pre-launch diagnostics recorded: (1) failure taxonomy clean — promo 45 `AssertionError`, 2 `TypeError`, 1 `IndexError`, 1 `RecursionError`, **0 `MissingEntryPoint`/0 `TimeoutError`/0 `OracleOutputError`**, 0 empty extracted code; anchor `AssertionError` 8/8; (2) E0 pass@1 is above the 0.45–0.65 sweet-spot band (not a harness bug; 49/170 promo failures remain as mining headroom); (3) v10's Kaggle `Mbpp/599` `ref_time_s=31.75 s` validates the `b722808` timeout widening (candidate cap 300 s, canonical 600 s), full run skips the repeat self-test via `RUN_CANONICAL_SELF_TEST=False` while enforcing the pinned manifest; (4) wall-clock projection ≈7–10 h typical for 3 gens (thin margin vs. 12 h session cap if thinking tokens approach the 2048 cap)
- Added `RUN_CANONICAL_SELF_TEST` and `summarize_error_taxonomy` (recorded/printed per split in `eval_split`); tests now 34/34 passing
- Updated `experiments/e0e3_1p5_smoke_e0.md`, `docs/roadmap.md`, `notebooks/kaggle_v0_bootstrap.ipynb`; launched `RUN_GENERATIONS=3` from `main` at `fb9569c` with `RUN_CANONICAL_SELF_TEST=False` (kernel `arshmicrosoft/tinyrsi-v0-phase-1-5-e0-e3-qwen3-4b`, kernelId 154835226)
- Full-run v1 errored in Generation 1 Stage A: `generate_batch` returns `(decoded, n_tokens)`, but `mine_asymmetric_frontier` did `.extend(generate_batch(...))` in Stages A/B/C, leaking a list/tuple into `extract_python_code`. Fixed by unpacking all three call sites (`af37e47`), added mining diagnostics `stage_b_rollouts`/`truncated_think`/`stage_c_rollouts`/`stage_c_truncated` and a tuple-returning mining regression test (35/35 tests); v2 running on the same kernel (version 2)

## 0.0.6 — Phase 1.5 smoke hardening (EvalPlus 0.2.1 oracle + splits)
- Pinned `evalplus==0.2.1` in the notebook install cell (0.3.1 resolved to 0.2.1 anyway on Kaggle Python 3.13, after backtracking); kept the full core pip list + `protobuf>=6.31.1`, no `-q`/`-U`
- Corrected EvalPlus dataset counts from the real 0.2.1 release: MbppPlus is **399** tasks (not 378), HumanEvalPlus 164 → **563** total; split sizes `dev_diag=200, cand_select=60, anchor=30, promo_gate=170, sealed_final=103` (remainder). New cache file `splits/evalplus_4tier.json` avoids the stale v9 split cache
- **Lossless recursive JSON codec** (`_json_pack` + `json_object_hook`) with `__complex__`, `__tuple__`, `__set__`, `__bytes__` tags, used by `save_json_atomic`, `load_json_file`, and oracle payloads. Fixes v8/v9 `Object of type complex is not JSON serializable` during split persistence/oracle payloads and preserves tuple inputs (`Mbpp/106`, `580`, `720`, `793`) that plain JSON silently turned into lists. Unknown types raise `TypeError` (no silent `default=str` for splits/payloads)
- **Oracle worker aligned with `evalplus.eval.unsafe_execute`**: special oracles `are_equivalent` (any executed output), `sum_div` (also accepts `0`), MBPP output-not-`None` for `check_str` / `text_match_three` / `text_starta_endb` (fixes `re.Match` identity mismatches); generic exact equality then allclose with the task's real `atol` (missing `atol` remains 0.0; float expected + `atol==0` falls back to `1e-6`); worker stdout redirected to stderr, parent parses the last JSON line and fails closed on missing verdict. HumanEval/32 `find_zero` intentionally uses generic comparison: EvalPlus 0.2.1's `_poly` assert rejects the canonical solution itself on 5/888 release inputs (residuals up to 2.8e20), which would make the 563/563 canonical gate impossible
- Malformed `Mbpp/793` `plus_input = {}` normalized via `_as_input_list` (official evaluation iterates it as zero plus inputs)
- **Per-task oracle timeout** replacing the fixed 5s: `verify_all_canonicals` times each canonical (600s ceiling for the self-test) and records `ref_time_s`; `_task_timeout_s = max(3, min(300, 3*ref_time_s + 1.5))` (300s without a measurement); parent waits `timeout_s + 2`. Needed because canonical `Mbpp/599` takes ~15–19s for one pass locally and can be much slower on Kaggle's CPU; the 300s cap avoids spurious timeouts for valid solutions on slow hosts
- Promo gate partitioned exhaustively via `_promo_batch_sizes`: `[43,43,42,42]` for 170/4 batches in full runs, `[170]` for smoke; `promo_batch_range` slices gates
- Training fixes: global cosine LR schedule (10% warmup, 3 epochs), rewritten `train_orthogonal_lora` that copies the best epoch into `out_dir` root (no `rmtree` race), returns `selected_epoch`/`best_epoch_dir`/`cand_select` metrics and `epoch_scores`; Stage C `rep_outs.extend` fix; `cand_select` gate skips `promo_gate` unless the best epoch strictly beats the parent and records `promo_gate_skipped` in the ledger
- Tests: AST-based coverage for the codec round-trip (complex/tuples/sets/bytes/nested), worker special oracles and tuple preservation, `_as_input_list`/`_task_timeout_s`, promo batch partition, cosine schedule, and source invariants; regenerated `notebooks/kaggle_v0_bootstrap.ipynb` (9 cells)
- Docs: updated `configs/base.yaml`, `docs/roadmap.md`, `experiments/e0e3_1p5_smoke_e0.md` (v1–v9 failure ledger, real v9 runtime environment, local oracle verification)

## 0.0.5 — Phase 1.5 signal calibration (implemented)
- Replaced MBPP sanitized (257 tasks) with mbppplus+humanevalplus (542 tasks at implementation time; corrected to 563 in 0.0.6, EvalPlus 80× expanded tests)
- Split sizes: dev_diag=200, cand_select=60, anchor=30, promo_gate=170, sealed_final=82 (corrected to 103 in 0.0.6)
- Two-stage asymmetric mining: fast greedy pass@1 filter → thinking=True k=4 on failures only
- EvalPlus differential oracle: canonical vs candidate on base+plus inputs, single subprocess
- Clean </think> extractor with require_end_think; single-shot training targets only (no REPAIR_TEMPLATE dilution)
- Cosine LR (10% warmup) + epoch checkpoints, cand_select gate before spending promo_gate
- Updated `configs/base.yaml`, `tests/test_notebook_builder.py`

## 0.0.4 — E0→E3 Kaggle benchmark (null result)
- Full 3-generation governed run completed on Kaggle T4 ×2 (`arshmicrosoft/tinyrsi-v0-e0-e3-qwen3-4b` v2)
- E0 baseline: anchor 0.560, promo 0.745; 4-bit NF4 + FP16 + SDPA on Qwen3-4B
- Zero generations promoted: all failed G1 (paired bootstrap CI ≤ 0); sealed audit delta = 0.0
- Governance gate correctly blocked all unverified candidates; documented refutation
- Experiments recorded in `experiments/e0e3_kaggle_2026-12-24.md`; roadmap Phase 1 marked complete

## 0.0.3 — Kaggle tooling
- Project-local `kaggle` skill (`.opencode/skills/kaggle/SKILL.md`) + Kaggle MCP entry in `.opencode/opencode.json`
- Node.js REST helpers in `tools/kaggle/`: `kaggle-api.mjs` (push/status/output/list), `poll-and-get.mjs`, `gpu-notebook.ipynb`
- Helpers validate the notebook is nbformat-4 JSON before pushing (raw Python `text` is rejected by Kaggle)
- Tests: `tests/test_kaggle_tooling.py` (dry-run push payload, skill/config checks, node syntax)
- Rewrote `notebooks/kaggle_v0_bootstrap.py` into a 9-cell E0–E3 notebook: disjoint 4-tier MBPP splits with manifest hash, fresh rotating promo batches, subprocess-isolated oracle, paired bootstrap CI gate (G1–G5), fresh base loads per phase, sealed final audit
- Added `scripts/build_kaggle_notebook.py` and generated `notebooks/kaggle_v0_bootstrap.ipynb`; tests in `tests/test_notebook_builder.py`

## 0.0.2 — documentation lock
- Canonical `docs/breakthroughs.md` (B1–B4 + falsification tests + experiment mapping)
- Kaggle guide: scientific checkpoints + no-MCP note; cells live only in the notebook
- Repository metadata set for `soggybiscuits02/TinyRSI`; CI workflow runs the CPU tests on Python 3.10–3.12

## 0.0.1 — v0 skeleton
- Repo structure, docs (architecture/maths/proofs/benchmarks/experiments/governance/literature/kaggle/roadmap)
- LaTeX litepaper + references.bib
- Kaggle v0 bootstrap (E0-E3), core modules (oracle, frontier, O-LoRA, UCB, splits, gate)
- Tests: oracle, splits, governance
