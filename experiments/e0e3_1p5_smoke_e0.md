# E0 Phase 1.5 Smoke — Kaggle status (updated 2026-12-25)

- **Kernel:** `arshmicrosoft/tinyrsi-v0-phase-1-5-e0-smoke-qwen3-4b` (private, kernelId `154647103`)
  https://www.kaggle.com/code/arshmicrosoft/tinyrsi-v0-phase-1-5-e0-smoke-qwen3-4b
- **Purpose:** E0-only smoke verification (`RUN_GENERATIONS = 0`) of the Phase 1.5 code path:
  `evalplus==0.2.1` install, canonical oracle sanity (563/563 required), E0 anchor/promo_gate
  pass@1, VRAM, runtime per task. Validates the harness before spending GPU-hours on the
  3-generation run.
- **Status:** v1–v9 ended in `error`; **v10 completed cleanly** (`status=complete`,
  563/563 canonicals, E0 results below). The full 3-gen run **v2 is running** after v1 errored
  on a mining tuple-unpack bug (fixed; see §"3-generation run" below).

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
- Full-run kernel is built from latest `main` and sets `RUN_CANONICAL_SELF_TEST = False`:
  the 563-task canonical self-test is skipped (saving the repeated self-test cost), while
  `build_evalplus_splits` still enforces the pinned `EXPECTED_MANIFEST_SHA256`
  (`4222cf44…3256b4`). Candidates use the 300 s default per-task oracle timeout.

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

- Expected regime (500–800 avg thinking tokens, UCB explores `k=4` then `k=8` then likely
  `k=4`): **≈7–10 h for 3 gens**, plus E0 (~10.4 min gen + verify) and sealed audit
  (~12–14 min for base + best over 103 tasks). This is within Kaggle's typical 12 h GPU
  session cap, but with **thin margin**.
- High-token regime (all thinking rollouts near the 2048 cap): the `k=8` generation alone
  spends up to ~8.4 h in Stage B; the full 3-gen run would exceed 12 h.
- Checkpointing caveat: atomic per-generation artifacts (`logs/ledger.json`,
  `logs/gen*_train_info.json`, `logs/experiences.jsonl`, `adapters/gen_*`, result JSONs) are
  written after each generation, but Cell 7 currently initializes fresh state at kernel
  start and does not auto-load a previous ledger. A session timeout would require
  downloading the per-gen artifacts and restoring/resuming from them (or running fewer
  generations per session) before launching remaining gens.

## 3-generation run (launched 2026-12-25; v1 error fixed → v2 running)

- **Kernel:** `arshmicrosoft/tinyrsi-v0-phase-1-5-e0-e3-qwen3-4b` (private, kernelId `154835226`)
  https://www.kaggle.com/code/arshmicrosoft/tinyrsi-v0-phase-1-5-e0-e3-qwen3-4b
- **v1 (source `b4dee6f`, version 1): `error` after ~18 min, inside Generation 1 before any output artifacts were written.**
  - The full-run path was exercised correctly up to mining: `RUN_CANONICAL_SELF_TEST=False` skipped the self-test with pinned manifest verified; `Split counts` and manifest matched; E0 anchor `0.733 (22/30)` / promo batch0 `0.698 (30/43)` (full-run partition is 4 × `[43,43,42,42]`, so batch0 is 43 tasks); taxonomy E0 anchor `{'AssertionError': 8}`, promo `{'AssertionError': 11, 'TypeError': 2}`.
  - **Root cause:** `AttributeError: 'list' object has no attribute 'strip'` in `extract_python_code(raw)` called from `mine_asymmetric_frontier` Stage A. `generate_batch` now returns `(decoded_list, n_tokens)` (for tok/s accounting), but all three mining stages still did `*.extend(generate_batch(...))`, inserting the tuple/list instead of the decoded strings. v10 (`RUN_GENERATIONS=0`) skipped Cell 7 entirely, so this call path was untested on Kaggle.
  - **Fix (`af37e47`):** unpack `(batch_fast, _)`, `(batch_outs, _)`, `(rep_batch, _)` at all three `generate_batch` call sites; added explicit mining diagnostics `stage_b_rollouts`, `truncated_think`, `stage_c_rollouts`, `stage_c_truncated`; added a regression test that executes `mine_asymmetric_frontier` with a tuple-returning `generate_batch` stub and truncation cases. Tests: **35/35 passing**; notebook rebuilt.
- **v2 (source `af37e47`, version 2): `running`** — generated temp notebook with `RUN_GENERATIONS = 3` and `RUN_CANONICAL_SELF_TEST = False` (pinned manifest still enforced; default 300 s candidate oracle timeout). Poller attached (30 s interval, max 1440 polls ≈ 12 h), log file
  `C:\Users\ez\AppData\Local\Temp\opencode\tinyrsi_1p5_e0e3_full_v2_poll.txt`.
- **Outcome:** pending. Claim an RSI gain only if ≥1 generation is promoted with G1
  `ci_low > 0` and G2–G5 pass; record `logs/ledger.json`, `logs/run_summary.json`,
  `logs/sealed_audit.json`, and per-gen gate details when complete.

## Next Action

| Result | Next Step |
|---|---|
| 3-gen v2 run in progress | Wait for completion, download `ledger.json`/`run_summary.json`/`sealed_audit.json` + per-gen details, verify gates from actual logs |
| Full-run v1 errored at Stage A | Fixed `generate_batch` tuple-unpack in all mining stages (`af37e47`); relaunched as v2 with truncation counters and regression test |
| v10 complete: canonical oracle 563/563; taxonomy clean; E0 0.712/0.733 above band but 49 promo failures remain | Done: 3-gen run launched (kernel `arshmicrosoft/tinyrsi-v0-phase-1-5-e0-e3-qwen3-4b`) |
| 3-gen: any generation promotes with G1 `ci_low > 0` and G2–G5 pass | Record ledger/run_summary/sealed_audit; Phase 1.5 exit achieved; proceed toward Phase 2 |
| 3-gen: no generation passes G1 | Document result honestly (do not claim RSI gain); inspect per-gen `mine_mins`/`train_mins`, `truncated_think` rate, and `gate` fields |
| Kernel hits 12 h or errors mid-run | Download output artifacts; restore per-gen checkpoints and resume remaining generations or re-scope |
| v10: canonical oracle <563/563 or harness exception | Pull full output with `tools/kaggle/kaggle-api.mjs output`; fix fail-closed and re-run smoke |
