# Changelog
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
