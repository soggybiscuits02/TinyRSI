# Changelog
## 0.0.5 — Phase 1.5 signal calibration (implemented)
- Replaced MBPP sanitized (257 tasks) with mbppplus+humanevalplus (542 tasks, EvalPlus 80× expanded tests)
- Split sizes: dev_diag=200, cand_select=60, anchor=30, promo_gate=170, sealed_final=82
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
