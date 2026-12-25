# E0 Phase 1.5 Smoke — Kaggle status (updated 2026-12-25)

- **Kernel:** `arshmicrosoft/tinyrsi-v0-phase-1-5-e0-smoke-qwen3-4b` (private, kernelId `154647103`)
  https://www.kaggle.com/code/arshmicrosoft/tinyrsi-v0-phase-1-5-e0-smoke-qwen3-4b
- **Purpose:** E0-only smoke verification (`RUN_GENERATIONS = 0`) of the Phase 1.5 code path:
  `evalplus==0.2.1` install, canonical oracle sanity (563/563 required), E0 anchor/promo_gate
  pass@1, VRAM, runtime per task. Validates the harness before spending GPU-hours on the
  3-generation run.
- **Status:** v1–v9 ended in `error`; **v10 is the first run with the complete hardened
  harness — results pending (see placeholders below).**

## Runtime environment (observed in Kaggle logs, v9)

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

## Kaggle v10 results (pending — fill from v10 output)

### 1. Canonical oracle sanity (critical gate)

| Metric | Expected | Actual |
|---|---|---|
| `verify_all_canonicals` | 563/563 (100%) | *(pending)* |
| Manifest SHA256 in log | `4222cf44…3256b4` | *(pending)* |
| Pip versions (`evalplus`, `protobuf`) | `0.2.1`, `>=6.31.1` | *(pending)* |

If < 563/563, there is a harness bug — do not trust any pass@1 score.

### 2. E0 frozen baseline (greedy pass@1, `enable_thinking=False`)

| Split | Pass@1 | Passed / N | Time | Tokens/s |
|---|---|---|---|---|
| `anchor` (30) | *(pending)* | *(pending)* | *(pending)* | *(pending)* |
| `promo_gate` batch0 (170 for smoke) | *(pending)* | *(pending)* | *(pending)* | *(pending)* |

Expected range: 0.45–0.65 (EvalPlus expanded tests drop Qwen3-4B from ~74% MBpp sanitized
into the learnable zone).

### 3. Hardware & timing

| Metric | Actual |
|---|---|
| Model load time | *(pending)* s |
| CUDA allocated MB | *(pending)* |
| CUDA reserved MB | *(pending)* |
| Inference tokens/s | *(pending)* |

## Next Action

| Result | Next Step |
|---|---|
| v10: canonical oracle 563/563 + E0 pass@1 in expected range | Launch 3-generation Phase 1.5 run (`RUN_GENERATIONS=3`) |
| v10: canonical oracle <563/563 or harness exception | Pull full output with `tools/kaggle/kaggle-api.mjs output`; fix fail-closed and re-run smoke |
| v10: pass@1 far outside expected range | Investigate prompt/oracle mismatch before training |
