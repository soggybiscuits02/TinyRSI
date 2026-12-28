# E0 Phase 1.5 Smoke — Kaggle status (updated 2026-12-27)

- **Kernel:** `arshmicrosoft/tinyrsi-v0-phase-1-5-e0-smoke-qwen3-4b` (private, kernelId `154647103`)
  https://www.kaggle.com/code/arshmicrosoft/tinyrsi-v0-phase-1-5-e0-smoke-qwen3-4b
- **Purpose:** E0-only smoke verification (`RUN_GENERATIONS = 0`) of the Phase 1.5 code path:
  `evalplus==0.2.1` install, canonical oracle sanity (563/563 required), E0 anchor/promo_gate
  pass@1, VRAM, runtime per task. Validates the harness before spending GPU-hours on the
  3-generation run.
- **Status:** v1–v9 ended in `error`; **v10 completed cleanly** (`status=complete`,
  563/563 canonicals, E0 results below). The full 3-gen run v2 ended in `error` after
  ~5.12 h: mining completed (19 frontier examples, 61% thinking truncation), then the first
  LoRA training backward pass OOM'd (gradient checkpointing was silently disabled because the
  wrapped base stayed in eval mode). Fixes are implemented and locally tested (38/38); see
  §"3-generation run" below for the v2 evidence and v3 hardening.

## Runtime environment (observed in Kaggle logs, v10)

| Component | Version / value |
|---|---|
| GPU | Tesla T4 ×2, 15.64 GB VRAM each, CC 7.5 |
| Python | 3.13.16 |
| PyTorch | 2.11.0+cu130 |
| transformers | 4.57.6 |
| peft | 0.21.2 |
| bitsandbytes | 0.51.0 |
| accelerate | 1.15.0 |
| datasets | 4.8.5 |
| evalplus | 0.2.1 (pinned; installed from PyPI) |
| protobuf | 7.36.2 (satisfies `protobuf>=6.31.1`) |

Model: `Qwen/Qwen3-4B`, 4-bit NF4 + double quant, FP16 compute, `attn_implementation="sdpa"`,
`DEVICE="cuda:0"`.

## Splits (EvalPlus 0.2.1 release data, seed 42)

EvalPlus 0.2.1 ships MbppPlus v0.1.0 (399 tasks) + HumanEvalPlus v0.1.9 (164 tasks) = 563 tasks.
`sealed_final` is the remainder after the four fixed splits.

| Split | Count |
|---|---:|
| `dev_diag` | 200 |
| `cand_select` | 60 |
| `anchor` | 30 |
| `promo_gate` | 170 |
| `sealed_final` | 103 |

Manifest SHA256 (sorted `task_id` per split, verified identical across v7–v9 logs and a local
rebuild from the real release files):
`4222cf4430b8870194ffcfb8d023e46f797c7629e7e6e2cb9c2a27f75b3256b4`.

Promo batches: `RUN_GENERATIONS=0` → 1 × `[170]`; full 3-generation run → 4 × `[43, 43, 42, 42]`
(disjoint, exhaustive, verified by tests).

## v1–v9 failure ledger (all smoke runs ended `error`)

| Version | Failure | Root cause / fix |
|---|---|---|
| v1 | `CalledProcessError`: `No matching distribution found for evalplus>=1.2.0` | Removed nonexistent version constraint |
| v2 | `VersionError: Detected incompatible Protobuf Gencode/Runtime versions ... gencode 6.31.1 runtime 5.29.6` (also pip installed `evalplus-0.3.1`) | Restored full core pip list without `-q`/`-U`, added `protobuf>=6.31.1`; later pinned `evalplus==0.2.1` |
| v3 | `ModuleNotFoundError: No module named 'bitsandbytes'` | Restored all core packages in the install cell |
| v4 | `TypeError: Object of type complex is not JSON serializable` in `build_evalplus_splits` → `json.dump(splits, f)` | Added lossless JSON codec (`_json_pack`/`json_object_hook`); later moved payload/persistence to it |
| v5 | `NameError: name 'save_json_atomic' is not defined` in `build_evalplus_splits` | Moved `save_json_atomic` into Cell 3 before first use |
| v6 | Oracle self-test `AssertionError: {"ok": false, "err": "SystemExit: 0"}` | Worker exit-code/JSON parsing fix (verdict no longer lost when worker exits non-zero) |
| v7 | Oracle self-test `AssertionError: PASS` (negative test got `"PASS"` as error message) | Worker `for-else` fix so `ok=False` persists on mismatch and message fallback fixed |
| v8 | `TypeError: Object of type complex is not JSON serializable` in `verify_all_canonicals` → `verify_evalplus` → `json.dumps(...)` | Oracle payload now encoded through `_json_pack` (recursively tags complex/tuple/set/bytes) |
| v9 | Same `TypeError` at `verify_evalplus` payload dump | Same fix as v8 (v8 commit predated the payload codec change) |

Notes:
- v6–v9 logs confirm `Split counts: {'dev_diag': 200, 'cand_select': 60, 'anchor': 30, 'promo_gate': 170, 'sealed_final': 103}` and the manifest hash above.
- v8/v9 `splits.json` artifacts were written by the old `default=str` code, so complex values became strings and tuples became lists; they are not valid oracle inputs and were not used for the current verification.

## Local pre-flight verification (real EvalPlus 0.2.1 release data, no GPU)

Downloaded the actual release files used by `evalplus==0.2.1`
(`MbppPlus.jsonl.gz` v0.1.0 = 399 tasks, `HumanEvalPlus.jsonl.gz` v0.1.9 = 164 tasks),
applied the official `mbpp_deserialize_inputs`, reproduced the identical shuffled splits
(manifest hash matches), and ran the notebook's extracted `verify_evalplus` against every
canonical solution:

| Check | Result |
|---|---|
| Canonical oracle check over all splits | **563/563 pass, 0 failures** in 186.3 s (one subprocess per task) |
| Codec round-trip (`_json_pack` → JSON → `json_object_hook`) | 10.7 MB payload written in 1.4 s; complex preserved (`Mbpp/124` → `(0.0, 1j)`, `Mbpp/252` → `1+0j`); tuples preserved (`Mbpp/720`, `Mbpp/580`, `Mbpp/106`); `Mbpp/793` `plus_input` normalized to `[]` |
| Slowest measured canonical runtime (`ref_time_s`) | `Mbpp/599` ≈ 18.5 s, `HumanEval/139` ≈ 4.4 s, `Mbpp/392` ≈ 3.9 s, `Mbpp/603` ≈ 3.1 s, `Mbpp/255` ≈ 3.1 s |

Harness semantics that make the gate sound:
- **Lossless recursive JSON codec:** `_json_pack`/`json_object_hook` tags `__complex__`,
  `__tuple__`, `__set__`, `__bytes__`; used by `save_json_atomic`, `load_json_file`, and oracle
  payloads. Unknown types raise `TypeError`.
- **Oracle aligns with `evalplus.eval.unsafe_execute`** for the MBPP special oracles:
  `are_equivalent` accepts any executed output; `sum_div` also accepts `0`;
  `check_str` / `text_match_three` / `text_starta_endb` check output is not `None`
  (avoids `re.Match` identity mismatch). Generic comparison: exact equality first, then
  allclose at the task's real `atol` (raw `atol` preserved; if `atol == 0` and expected is
  float, use `1e-6`).
- **HumanEval/32 `find_zero` intentionally uses generic comparison** (not the EvalPlus
  `_poly(*inp, out) <= atol` assert): in evalplus 0.2.1 the canonical `find_zero` solution
  violates that assert on 5 of 888 release inputs (residuals up to 2.8e20), so the official
  special check would reject the canonical itself and make a 563/563 gate impossible.
- **Per-task timeout:** `verify_all_canonicals` records `ref_time_s` per task (600 s ceiling
  for the canonical self-test); candidate verification uses
  `max(3, min(300, 3*ref_time_s + 1.5))` seconds (300 s if unmeasured). The old fixed 5 s
  timeout would fail valid canonicals such as `Mbpp/599`; the 300 s cap keeps slow Kaggle
  CPUs from producing spurious timeouts for valid solutions.
- **Isolation:** `_ORACLE_WORKER` runs in `python -I` with stdout redirected to stderr while
  user code executes; parent parses the last JSON line and fails closed on a missing verdict.
- **Stale cache guard:** `EXPECTED_MANIFEST_SHA256` is pinned; a mismatched
  `splits/evalplus_4tier.json` cache is rebuilt from the pinned EvalPlus data.
- **Canonical self-test gate:** `verify_all_canonicals(SPLITS)` raises if any of the 563
  canonical solutions fails, so no pass@1 number is produced from a broken oracle.

## Kaggle v10 results (`status=complete`, 2026-12-25)

v10 was pushed from commit `f5390f0` (before the timeout widening `b722808` and the
taxonomy/self-test flag `0a7005c`). It completed cleanly; the 3-generation run uses the
newer `main` with `RUN_CANONICAL_SELF_TEST=False`.

### 1. Canonical oracle sanity (critical gate)

| Metric | Expected | Actual |
|---|---|---|
| `verify_all_canonicals` | 563/563 (100%) | **563/563 pass, 0 failures** |
| Manifest SHA256 in log | `4222cf44…3256b4` | `4222cf44…3256b4` (matches) |
| Pip versions (`evalplus`, `protobuf`) | `0.2.1`, `>=6.31.1` | `0.2.1`, `7.36.2` |
| Slowest measured canonical (`ref_time_s`) | measured | `Mbpp/599` 31.7472 s; `HumanEval/139` 4.9025 s; `Mbpp/271` 4.4622 s; `Mbpp/392` 4.4110 s; `Mbpp/603` 3.9156 s |

The measured `Mbpp/599` 31.75 s canonical time on Kaggle confirms the old 60 s candidate
cap was too tight; `b722808` now uses `max(3, min(300, 3*ref_time_s + 1.5))` (≈96.7 s for
this task, 300 s default when unmeasured) and a 600 s ceiling for the canonical self-test.

### 2. E0 frozen baseline (greedy pass@1, `enable_thinking=False`)

| Split | Pass@1 | Passed / N | Gen time | Tokens/s |
|---|---|---|---|---|
| `anchor` (30) | **0.733** | 22/30 | 83.0 s | 36.9 |
| `promo_gate` batch0 (170 for smoke) | **0.712** | 121/170 | 540.5 s | 31.5 |

Expected band was 0.45–0.65. E0 is **above** the band (0.712–0.733), not below it: this is
not a harness failure (no prompt/oracle error classes dominate the failures) — Qwen3-4B is
simply stronger than expected on these EvalPlus splits. There is still learnable headroom:
49/170 promo tasks (28.8%) and 8/30 anchor tasks fail. With N=170 paired tasks, roughly
5 net wins with no regressions is the ballpark needed for `ci_low > 0` (exact threshold
depends on which tasks flip; see the paired bootstrap).

### 3. Hardware & timing

| Metric | Actual |
|---|---|
| Model load time | 49.8 s |
| CUDA allocated MB | 2653.2 |
| CUDA reserved MB | 4087.3 |
| Inference tokens/s | 31.5 (promo, 170 tasks), 36.9 (anchor, 30 tasks) |
| Kernel wall-clock (poll-to-complete) | ~17 min (68 × 15 s polls; includes pip install, dataset download, 563-task canonical self-test, load, E0) |

## Four pre-launch diagnostics

### 4.1 Failure taxonomy (`summarize_error_taxonomy` logic on downloaded details JSONs)

| Split | Failures | Taxonomy | Empty extracted code | Notes |
|---|---:|---|---:|---|
| E0 `anchor` | 8 / 30 | `AssertionError: 8` | 0 | Failures: `Mbpp/603`, `Mbpp/278`, `Mbpp/641`, `Mbpp/639`, … |
| E0 `promo_gate` batch0 | 49 / 170 | `AssertionError: 45`, `TypeError: 2`, `IndexError: 1`, `RecursionError: 1` | 0 | `TypeError`: `Mbpp/431` (unhashable `list`), `Mbpp/117` (`float()` on `list`); `IndexError`: `Mbpp/113`; `RecursionError`: `Mbpp/100` |

- `MissingEntryPoint`: **0 / 200** (0%, far below the 3% concern threshold) — prompt/signature
  templates are clean on both MbppPlus and HumanEvalPlus.
- `TimeoutError`: **0 / 200**; `OracleOutputError`: **0 / 200**; `TruncatedThinkError`: N/A in
  E0 (greedy, thinking off).
- Every failure had non-empty extracted code; 45/49 promo failures are ordinary logic
  mismatches (`AssertionError`), which is the intended mining frontier for Phase 1.5.

### 4.2 Sweet-spot check

E0 promo pass@1 is **0.712 (121/170)**, above the 0.45–0.65 band; anchor is **0.733
(22/30)**. Decision: proceed — do not tune prompts/oracle downwards just to hit the band.
The 49 promo failures (28.8%) are sufficient signal for asymmetric frontier mining, and
G1 still requires a statistically positive paired gain on the disjoint promo batch.

### 4.3 Canonical wall-clock / caching for the 3-generation run

- v10 proved `563/563` on Kaggle and wrote `splits/evalplus_4tier.json` with per-task
  `ref_time_s`; local verification took 186.3 s and Kaggle's shared CPU is slower
  (e.g. `Mbpp/599` 31.75 s on Kaggle).
- Full-run kernel sets `RUN_CANONICAL_SELF_TEST = False`: the 563-task canonical self-test
  is skipped (saving the repeated self-test cost), while `build_evalplus_splits` still
  enforces the pinned `EXPECTED_MANIFEST_SHA256` (`4222cf44…3256b4`).
- **Embedded per-task timings (v3 fix):** the 563 measured v10 Kaggle `ref_time_s` values
  (min 0.0511 s, median 0.0545 s, max 31.7472 s for `Mbpp/599`) are embedded as
  `REF_TIME_S_BY_TASK` and applied to splits even when the self-test is skipped. Candidate
  timeouts are therefore `max(3, min(300, 3*ref_time_s + 1.5))` per task (median 3.0 s,
  max 96.74 s for `Mbpp/599`; 8 tasks >10 s) rather than the old 300 s default. v2 spent
  ~900 s on 3 `TimeoutError`s in parent `cand_select` because it used the 300 s default;
  with embedded timings those three timeouts cost ~9 s total. Missing tasks still fall back
  to 300 s and a warning is printed.

### 4.4 Full `RUN_GENERATIONS=3` wall-clock projection

Measured greedy throughput on v10 Kaggle T4: `3.12 s/task` overall (`540.5/170` promo,
`83.0/30` anchor), `31.5–36.9 tok/s`, `49.8 s` per fresh 4-bit model load. `eval_split`'s
`gen_sec` excludes per-task subprocess verification (~0.5–1 s/task on Kaggle CPU).

| Component | Per-generation estimate |
|---|---|
| Mining Stage A (200 greedy dev_diag + verify + load) | ~12–13 min |
| Mining Stage B: ~58 failed dev tasks × k rollouts (`MAX_NEW_TOKENS_THINK=2048`, thinking on) | **K=4:** ~35 min @300 tok/rollout, ~98 min @800, ~251 min @2048 cap. **K=8:** ~70 min @300, ~197 min @800, ~502 min @2048 |
| Mining Stage C repair (subset of unsolved failures, thinking on) | ~5–20 min typical (up to ~45 min at cap) |
| Parent `cand_select` eval (load + 60 tasks + verify) | ~4.5 min |
| Train 3 epochs + 3 epoch `cand_select` evals + loads | ~17–22 min |
| Gate evals (parent 43 promo + cand 43 promo + 30 anchor, 2 loads) | ~8 min (0 if `cand_select` gate blocks) |
| Per-task verification overhead across the above evals | ~10–12 min per gen |

- **Projection after v2 measurements:** v2 Gen1 single-GPU mining was **281.6 min**
  (`Stage A 779 s`, `Stage B 15,907 s ≈ 265 min` for 4×70 rollouts, `Stage C 220 s`),
  with **171/280 (61%) thinking outputs truncated** at the 2048-token cap and only **19
  unique frontier tasks** (`11/70`, `12/70`, `13/70`, `13/70` per rollout; 3 of the 13 in
  rollout 4 were new). Stage C repaired `0/16` (15/16 truncated).
- v3 uses **multi-GPU mining sharding** (one replica per visible GPU; prompts split into
  contiguous chunks, output order preserved) and **early stopping** (a task is dropped from
  later rollouts after its first verified win; Stage B stops at `target_examples`).
  Early-stop removes ~16–20% of Stage B task-rollouts; with two T4s wall-clock mining
  should be ≈1.7× faster than v2. Projected 3-gen mining: Gen1 `k=4` ≈1.8–2.0 h,
  Gen2 `k=8` ≈3.5–4.0 h, Gen3 `k=4` ≈1.8–2.0 h; training with gradient checkpointing
  re-enabled has not yet been timed on Kaggle (expected ~10–20 min/gen including
  `cand_select` evals). Total projection **≈8–10 h including E0 and sealed audit** — inside
  the 12 h T4 session cap with margin, but not guaranteed if thinking truncation rises.
- High-token regime (all thinking rollouts near the 2048 cap) or a third non-truncated
  `k=8` generation could still approach the 12 h cap. Checkpointing caveat remains: atomic
  per-generation artifacts (`logs/ledger.json`, `logs/gen*_train_info.json`,
  `logs/experiences.jsonl`, `adapters/gen_*`, result JSONs) are written after each
  generation, but Cell 7 initializes fresh state at kernel start and does not auto-load a
  previous ledger. A session timeout would require downloading the per-gen artifacts and
  restoring/resuming from them (or running fewer generations per session).

## 3-generation run (launched 2026-12-25; v1/v2 errored → v3 hardening)

- **Kernel:** `arshmicrosoft/tinyrsi-v0-phase-1-5-e0-e3-qwen3-4b` (private, kernelId `154835226`)
  https://www.kaggle.com/code/arshmicrosoft/tinyrsi-v0-phase-1-5-e0-e3-qwen3-4b
- **v1 (source `b4dee6f`, version 1): `error` after ~18 min, inside Generation 1 before any output artifacts were written.**
  - The full-run path was exercised correctly up to mining: `RUN_CANONICAL_SELF_TEST=False` skipped the self-test with pinned manifest verified; `Split counts` and manifest matched; E0 anchor `0.733 (22/30)` / promo batch0 `0.698 (30/43)` (full-run partition is 4 × `[43,43,42,42]`, so batch0 is 43 tasks); taxonomy E0 anchor `{'AssertionError': 8}`, promo `{'AssertionError': 11, 'TypeError': 2}`.
  - **Root cause:** `AttributeError: 'list' object has no attribute 'strip'` in `extract_python_code(raw)` called from `mine_asymmetric_frontier` Stage A. `generate_batch` now returns `(decoded_list, n_tokens)` (for tok/s accounting), but all three mining stages still did `*.extend(generate_batch(...))`, inserting the tuple/list instead of the decoded strings. v10 (`RUN_GENERATIONS=0`) skipped Cell 7 entirely, so this call path was untested on Kaggle.
  - **Fix (`af37e47`):** unpack `(batch_fast, _)`, `(batch_outs, _)`, `(rep_batch, _)` at all three `generate_batch` call sites; added explicit mining diagnostics `stage_b_rollouts`, `truncated_think`, `stage_c_rollouts`, `stage_c_truncated`; added a regression test that executes `mine_asymmetric_frontier` with a tuple-returning `generate_batch` stub and truncation cases. Tests: **35/35 passing**; notebook rebuilt.
- **v2 (source `af37e47`, version 2): `error` after ~5.12 h, inside Generation 1 before any ledger/training artifacts were saved.**
  - **Completed before failure:** E0 on the full-run batch partition: anchor `0.733 (22/30)`,
    promo batch0 `0.698 (30/43)`. Gen1 UCB action `FISHER_REPAIR_OLORA`. Stage A fast pass@1
    filter solved `130/200` dev_diag tasks in `778.9 s`, leaving 70 failed tasks. Stage B
    completed 4 rollouts × 70 tasks in `15,906.8 s` (`265.1 min`), solving `11, 12, 13, 13`
    per rollout; **19 unique frontier tasks** (training batch synth=19, replay=9;
    synth_ratio=0.679, external_ratio=0.321, distinct_ratio=1.000). **Truncation was high:**
    `truncated_think=171/280` (61.1%); Stage C repair produced `0/16` repairs with
    `15/16` truncated (`stage_b_rollouts=280`). Total mining `281.58 min`.
  - Parent `cand_select` pass@1 was `0.533 (32/60)`, gen time `176.4 s`, taxonomy
    `{'AssertionError': 23, 'TimeoutError': 3, 'IndexError': 2}`; the 3 timeouts used the
    old 300 s default and consumed ~900 s of the `1101.6 s` eval. No child promotion gate was
    reached, so no `logs/ledger.json`, `logs/run_summary.json`, `logs/sealed_audit.json`, or
    per-generation artifacts exist for v2. **No RSI claim can be made from v2.**
  - **Root cause (OOM at first training backward):**
    `OutOfMemoryError: CUDA out of memory. Tried to allocate 434.00 MiB` at
    `train_orthogonal_lora` line 409 `loss.backward()`; GPU 0 showed 13.73 GiB allocated by
    PyTorch / 14.18 GiB process use. Evidence: `load_base_model()` returns the model in
    `.eval()`; Transformers 4.57.6 `GradientCheckpointingLayer.__call__` only checkpoints
    when `self.gradient_checkpointing and self.training`. `get_peft_model()` wraps the base
    in a `PeftModel` whose wrapper is in train mode, but the wrapped base/decoder layers
    stayed in eval, silently disabling gradient checkpointing so every layer activation was
    retained. `prepare_model_for_kbit_training()` never calls `.train()`.
  - **v3 fixes (implemented; 41/41 local tests pass):**
    1. **Training:** call `peft_model.train()` after `get_peft_model()`, assert
       `gradient_checkpointing` layers exist and are all in training mode (fail closed),
       use the supported `gradient_checkpointing_kwargs={"use_reentrant": False}` (removed
       invalid `activation_checkpointing_kwargs` fallback and manual
       `enable_input_require_grads`), drop per-step output/loss references with
       `del out, task_loss, orth_loss, raw_loss, loss`, use
       `optimizer.zero_grad(set_to_none=True)`, and delete the per-epoch optimizer before
       loading a fresh base for `cand_select`.
    2. **Mining throughput:** load one adapter/base replica per visible GPU
       (`load_adapter_model(device_idx, parent_dir)`) and shard prompts across replicas in
       `generate_prompts_sharded` using a bounded thread pool, contiguous chunks, and
       per-model CUDA device contexts; tokenizer accesses are lock-guarded and output order
       is preserved. Early-stop drops a task from later Stage B rollouts after its first
       verified win and stops Stage B at `target_examples`; `stage_b_rollouts` counts actual
       sampled task-rollouts, and `p_hat` is estimated from trials actually run. Diagnostic
       stats now include `n_models`.
    3. **Oracle timeouts:** embedded all 563 measured v10 Kaggle `ref_time_s` values into
       `REF_TIME_S_BY_TASK` and applied them even when `RUN_CANONICAL_SELF_TEST=False`, so
       candidate timeouts use the measured per-task schedule instead of 300 s defaults
       (see §4.3).
    4. **Memory hygiene:** `clear_cuda_cache()` clears every visible GPU; mining, training,
       E0, and adapter evaluation release references before clearing.
    5. **Option B thinking-truncation rescue (mining only):** when a Stage B rollout leaves
       the initial extraction empty and its raw output has no closing think tag (the v2
       `truncated_think` case), keep the already-computed reasoning tokens, append
       `THINK_CONTINUATION_SUFFIX = "\n\nWait, I have enough analysis. Let me write the final
       solution now.\n</think>\n\n```python\n"`, and sample one short continuation
       (`THINK_CONTINUATION_MAX_NEW_TOKENS=512`, `THINK_CONTINUATION_TEMPERATURE=0.2`) via
       `generate_prompts_sharded(..., raw_prompts=True)` / `generate_continuation_batch`.
       Continuation tokenization uses `max_length=None` so the suffix is never cut off.
       Verified rescued code enters the same frontier, early-stop, and `p_hat` accounting;
       new stats `think_rescue_attempts`, `think_rescue_codes`, `think_rescue_wins` track
       attempts, syntactically extractable codes, and oracle-verified wins. Eval splits,
       prompts, and gates are unchanged. Option A was rejected because a concise-reasoning
       prompt changes every Stage B rollout's reasoning distribution, whereas Option B only
       spends ~512 extra tokens on traces already paid for. Recovery rate is unverified until
       a Kaggle run with thinking enabled completes; v3 diagnostic/smoke paths without
       truncation do not exercise it.
    6. **Peak-VRAM telemetry:** `cuda_peak_mem_mb()` wraps `max_memory_allocated` /
       `max_memory_reserved`; `train_orthogonal_lora` resets peak stats at the start of each
       epoch (excluding prior-epoch `cand_select` eval peaks), prints peak MB per epoch, and
       records the max training `peak_cuda_allocated_mb` / `peak_cuda_reserved_mb` in
       `train_info` (`logs/gen*_train_info.json`).
    Tests: **41/41 passing**; notebook rebuilt (9 cells).
- **v3 outcome (terminal `cancelAcknowledged` — hit Kaggle 12 h session cap during Gen 3):**
  **No generation promoted; no RSI claim.** Gen 1 and Gen 2 both completed and wrote
  `logs/ledger.json`, `logs/gen*_train_info.json`, and gate detail JSONs; Gen 3 did not finish,
  so `logs/run_summary.json` and `logs/sealed_audit.json` were not produced.
  - **VRAM (v3 GC fix confirmed):** training peak reserved **6,226.4 MB** (Gen 1, 5,810.3 MB
    allocated) and **5,196.7 MB** (Gen 2, 5,006.1 MB allocated) — far below the 15.64 GB T4 limit.
  - **E0:** anchor `0.733 (22/30)`; E0 promo batch0 `0.698 (30/43)`.
  - **Gen 1** (`FISHER_REPAIR_OLORA`, k=4): fast_solved `129/200`; frontier `36`; unsolved `35`;
    Stage C repaired `0/35` (35/35 truncated); Stage B `truncated_think=119/188`, rescue
    `119 attempts → 119 codes → 20 wins`; mining `198.6 min`, training `17.2 min`, gate `8.3 min`.
    Training batch `n_synth=36, n_replay=17` (`0.679/0.321/1.000`); loss `0.443 → 0.182 → 0.126`
    over 3 epochs; `cand_select` `0.533 → 0.567` (+2/60, selected epoch 2).
    Gate batch0 N=43: parent `31/43 (0.721)` → candidate `34/43 (0.791)`, delta `+0.0698`,
    95% CI `[-0.0465, +0.1860]`; anchor `0.733 → 0.667`. **G1 fail, G2 fail, G3–G5 pass.**
  - **Gen 2** (`DEEP_K8_REPAIR_OLORA`, k=8): fast_solved `129/200`; frontier `35`; unsolved `36`;
    Stage C repaired `0/36` (36/36 truncated); Stage B `truncated_think=250/364`, rescue
    `250 attempts → 250 codes → 21 wins`; mining `359.9 min` (~6 h), training `19.0 min`,
    gate `8.4 min`. Training batch `n_synth=35, n_replay=16` (`0.686/0.314/1.000`); loss
    `0.660 → 0.262 → 0.188`; `cand_select` `0.533 → 0.550` (+1/60, selected epoch 1).
    Gate batch1 N=42: parent `32/42 (0.762)` → candidate `28/42 (0.667)`, delta `-0.0952`,
    95% CI `[-0.2143, 0.0]`; anchor `0.733 → 0.600`. **G1 fail, G2 fail, G3–G5 pass.**
  - **Four root-cause diagnostics:**
    1. `lam_orth` was identically 0 in Gen 1 (`archive_dirs == []`); anchor forgetting came from
       overfitting ~52 examples at LR 1.5e-4 / wd 0.01 with only human-canonical replay (style
       mismatch vs. the model's own greedy distribution).
    2. Slicing 170 promo tasks across E0 + 3 generations re-created N≈43 batches (even smaller
       than Phase 1's N=51), so a +7.0% delta still had `ci_low = -0.0465`.
    3. Stage C had 100% truncation (71/71 across both gens) because it used `enable_thinking=True`;
       Option B rescue only ran on Stage B (Stage C's 71 truncations were never rescued). k=8
       doubled mining time (~6 h in Gen 2) with no improvement.
    4. `cand_select` +1–2 tasks on N=60 was within epoch-max noise.

## Phase 1.5b remediation (implemented; 1-gen Kaggle verification pending)

Fixes applied to `notebooks/kaggle_v0_bootstrap.py` (notebook rebuilt, **83/83 tests passing**):

| Fix | Change |
|---|---|
| **1 — G2 drift control** | Stage A captures verified greedy solutions as `on_policy_fast_replay`; `assemble_training_batch` mixes synthetic + canonical external (`max(3, ceil(0.45*n_synth))`) + up to 40 on-policy replay (G4/G5 enforced; `human_external_ratio` reported). Training: `LR=5e-5`, `WEIGHT_DECAY=0.1`, `LAM_BASE=0.01` with `lora_base_drift(peft_model) = Σ tr((BᵀB)(AAᵀ))` (equals `Σ‖BA‖²_F`, O(r²) memory). `cand_select` split 40 select / 20 retention; epoch selection maximizes `select_pass@1 − max(0, parent_retention − retention)`. |
| **2 — G1 power** | E0 evaluates anchor + cand_select only (never consumes a promo batch). `promo_gate` is partitioned into `max(1, RUN_GENERATIONS)` batches: default `RUN_GENERATIONS=2` → 85/85; 1-gen verification → one 170-task batch. Gate batch index is `gen-1`. |
| **3 — Stage C repair** | `enable_thinking=False`, `MAX_NEW_TOKENS_REPAIR=768`, `TEMPERATURE_REPAIR=0.4`; `ACTIONS=["FISHER_REPAIR_OLORA"]` (k=4 only, k=8 retired). |
| **4 — Mine cache** | `save_mine_cache`/`load_mine_cache` → `{ROOT}/cache/mined_gen{gen}.jsonl` + `.meta.json` (synth + on-policy replay + stats), validated by `k_rollouts` and manifest SHA; `/kaggle/input/tinyrsi-mine-cache` fallback; `TINYRSI_REUSE_MINE_CACHE=0` disables. |

**Verification protocol:** launch a 1-generation run (`RUN_GENERATIONS=1`,
`RUN_CANONICAL_SELF_TEST=False`) on kernel `arshmicrosoft/tinyrsi-v0-phase-1-5-e0-e3-qwen3-4b`
(one 170-task promo batch, k=4 only) and confirm before any multi-generation scaling:
Stage C repaired > 0, G2 anchor non-regression passes, G1 `ci_low > 0`, peak VRAM within budget.

**Launched 2026-12-28:** kernel `arshmicrosoft/tinyrsi-v0-phase-1-5-e0-e3-qwen3-4b` **version 4**
(kernelId 154835226), built from commit `a59e2de` with `RUN_GENERATIONS=1`,
`RUN_CANONICAL_SELF_TEST=False` (single 170-task promo batch). Outcome pending terminal status.

## Next Action

| Result | Next Step |
|---|---|
| Full-run v3 terminal (`cancelAcknowledged`, 12 h cap after Gen 2): both gens failed G1/G2; Stage C 0/71; VRAM fixed (peak reserved 6,226 MB) | Phase 1.5b fixes implemented (83/83 tests); launch 1-gen Kaggle verification (`RUN_GENERATIONS=1`, one 170-task promo batch) and inspect `ledger.json` / `gen1_train_info.json` |
| Phase 1.5b 1-gen: Stage C > 0%, G2 passes, G1 `ci_low > 0` | Record artifacts; scale to multi-generation (`RUN_GENERATIONS=2`, 85/85 batches); Phase 1.5 exit only after promotion with all G1–G5 |
| Phase 1.5b 1-gen: G1 or G2 still fails | Use `cache/mined_gen1.jsonl` to sweep O-LoRA hyperparameters (lr, lam_base, replay mix) in ~20–30 min/run; do not launch multi-gen or Phase 2 |
| Phase 2/3 | Paused until first proven promotion (G1 `ci_low > 0` + G2–G5) |
| Full-run v2 ended `error` (OOM at first training backward; 61% thinking truncation; 19 frontier tasks; parent cand_select 0.533) | Resolved: GC `.train()` + sharding + per-task timeouts + Option B rescue (v3 ran to session cap with 6.2 GB peak reserved) |
| v10 complete: canonical oracle 563/563; taxonomy clean; E0 0.712/0.733 above band | Done; seeded v3 and Phase 1.5b runs |
| Kernel hits 12 h or errors mid-run | Download output artifacts; restore per-gen checkpoints and resume remaining generations or re-scope |
