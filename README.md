# TinyRSI — Recursive Self-Improvement at 3–4B Scale

> **A governed, measurable, reversible self-evolution system for small language models.**
> TinyRSI does not chase "flawless" or unconstrained superintelligence in a single 4B checkpoint.
> It builds a **Compounding Intelligence Ratchet**: amortize expensive test-time search into cheap weights,
> grow horizontally via a composable adapter archive, and *learn which improvement operation to run next*
> under a fixed compute budget — with every promotion decided by an independent oracle, never by the model itself.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![ci](https://github.com/soggybiscuits02/TinyRSI/actions/workflows/ci.yml/badge.svg)](https://github.com/soggybiscuits02/TinyRSI/actions/workflows/ci.yml)
[![Status: Research Prototype v0](https://img.shields.io/badge/Status-v0%20Research-orange.svg)](#roadmap)
[![Base Model: Qwen3-4B](https://img.shields.io/badge/Base-Qwen3--4B-green.svg)](#quickstart)
[![Hardware: Kaggle T4×2 / P100](https://img.shields.io/badge/Hardware-Kaggle%20T4%C3%972%20%7C%20P100-lightgrey.svg)](#kaggle-v0-bootstrap)

---

## Table of Contents

- [What TinyRSI Is (and Is Not)](#what-tinyrsi-is-and-is-not)
- [The Three Hard Limits](#the-three-hard-limits)
- [The Four Breakthrough Mechanisms](#the-four-breakthrough-mechanisms)
- [Architecture at a Glance](#architecture-at-a-glance)
- [Quickstart](#quickstart)
- [Kaggle v0 Bootstrap](#kaggle-v0-bootstrap)
- [Experiment Matrix E0–E8](#experiment-matrix-e0e8)
- [Repository Structure](#repository-structure)
- [Documentation](#documentation)
- [Paper (LaTeX Litepaper)](#paper-latex-litepaper)
- [Governance & Safety](#governance--safety)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [Citation](#citation)
- [License](#license)

---

## What TinyRSI Is (and Is Not)

**TinyRSI is:** a research programme for *reliable, measurable, reversible* self-evolution at 3–4B scale.
Each generation proposes an intervention (context edit, task discovery, search-and-distill, verified SFT,
DPO, RLVR arm, or STOP), executes it in isolation, and promotes it **only if** it yields a statistically
credible gain on a fresh, blind promotion gate without unacceptable regressions on a foundational anchor suite.

**TinyRSI is not:**
- A claim that a 4B model can flawlessly self-improve without external grounding. Meta-analyses of verifiable
  math/code self-improvement show positive *average* gains with prediction intervals that still include regressions,
  and no automatic acceleration from more rounds alone.
- A monolithic weight-overwrite loop. That path hits catastrophic forgetting, tail collapse (MAD / Curse of Recursion),
  and reward hacking.
- A self-graded system. A 4B model is a *weak verifier*: semantic self-judging fails without an external oracle.
  Small verifiers are advisory filters only; promotion requires deterministic verification + a sealed gate.

**The research question (narrowed, falsifiable):**

> *At 3–4B scale and under a fixed compute budget, can a learned controller choose which improvement
> operation to run well enough to beat the best fixed schedule and simple adaptive baselines — on fresh
> tasks, without unacceptable regressions?*

This is deliberately narrower than "combine Absolute Zero + SEAL + LSE + DGM." Integration is engineering;
the contribution is the **compute-aware recursive improvement controller** and the governed ratchet around it.

---

## The Three Hard Limits

| # | Limit | Why it stalls naive RSI | TinyRSI attack |
|---|-------|-------------------------|----------------|
| 1 | **Weak-Verifier Ceiling** | A 4B model cannot reliably grade its own reasoning. Self-rewarding was demonstrated at 70B; small self-verifiers systematically misjudge corrections. | **ARDIV** — computational-asymmetry verification: brute-force oracle vs. fast candidate, differential falsification with deterministic counterexamples. |
| 2 | **4B Capacity & Autophagy Wall** | Continually updating one weight set overwrites earlier skills; training purely on self-output collapses tail diversity. | **O-LoRA + Skill-Adapter Archive** — frozen base as immutable kernel; new skills factorized into near-orthogonal low-rank adapters, dynamically composed at inference. |
| 3 | **Self-Play Plateau** | Unconstrained task generation wastes compute on trivial ($p\approx1$) or impossible ($p\approx0$) tasks where gradient signal $\approx 0$. | **Fisher Frontier + CE-SCoRe** — select tasks at $p\approx0.5$ (max natural-parameter Fisher information / reward variance $p(1-p)$), spend search/repair compute only on the frontier. |

A fourth, meta-level limit — *a static recipe cannot adapt when the bottleneck shifts* — is addressed by the
**Two-Level Meta-RSI controller** (contextual bandit over operators + bounded harness evolution).

---

## The Four Breakthrough Mechanisms

### B1 — ARDIV: Asymmetric Reduction & Differential Invariant Verification
Instead of asking the 4B model "is this correct?", force every candidate into a dual-representation check:
a naive $`O(2^N)`$/$`O(N^3)`$ reference solver + structural invariants vs. the fast candidate, compared over
100+ fuzzed inputs. Any mismatch yields an exact, deterministic counterexample $`x^*`$ — a zero-hallucination
failure signal. Anchored against human-written unit tests on seed problems; every promotion must pass an
untouched `promo_gate` the model never sees.

### B2 — O-LoRA: Orthogonal Skill-Subspace Factorization
Treat the frozen base $`\theta_0`$ as an immutable OS kernel. Train each new skill adapter $`A_k`$ with an
orthogonality penalty $`\lambda_{\text{orth}} \sum_{i < k} \|A_i A_k^\top\|_F^2`$ (row-space / input-subspace; $`O(r^2)`$ Gram form) so new skills live in
near-orthogonal subspaces and do not overwrite prior ones. A rank-8 adapter is ~15–25 MB; a Kaggle notebook
can archive 50+ adapters and compose only the top-$`m`$ at inference ($`\theta_{\text{eff}} = \theta_0 + \sum_{i \in \text{Top-}m} \alpha_i \Delta W_i`$),
scaling *effective* knowledge far past 4B parameters at 4B VRAM cost.

### B3 — Fisher Frontier + Counterexample-Guided SCoRe (CE-SCoRe)
Sample $`K \in [4, 8]`$ rollouts per task; score utility $`U(x) = \hat{p}(x)(1 - \hat{p}(x))\,(1 - \text{sim}(x, \mathcal{E}_{\text{archive}}))`$.
Drop $`p = 1`$/$`p = 0`$ tasks from gradient updates; spend heavy test-time compute (beam/repair) exclusively on
$`0 < \hat{p} < 1`$. For failures, feed the exact counterexample + execution trace back on-policy to generate a
repaired rollout $`y_{\text{fix}}`$; if the oracle passes, train on *both* the amortized solution
($`x \to y_{\text{fix}}`$) and the self-correction trace ($`x, y_{\text{fail}}, \text{err} \to y_{\text{fix}}`$).

### B4 — Two-Level Meta-RSI: Compute-Optimal Bandit + Bounded Harness Evolution
A UCB/contextual-bandit controller $`\pi_g`$ observes state $`s_g = [\text{pass@1},\ \text{pass@}k\text{ gap},\ \text{frontier density},\ \text{adapter count},\ \text{anchor drift}]`$
and selects the next operator (`OP_FRONTIER_DISCOVERY`, `OP_SEARCH_AND_REPAIR`, `OP_ORTHO_TRAIN`,
`OP_CONTEXT_EVOLVE`, `OP_CONSOLIDATE_OR_STOP`), updated by verified $`\Delta R_{\text{promo}} / \text{GPU-min}`$.
Level 2 proposes mutations to prompt templates / search parameters / mutation rules (versioned JSON/AST configs —
*never* the evaluator or gate), promoted only if they beat the parent harness at matched tokens.

> Each mechanism ships with an explicit **falsification test** (see [`docs/proofs.md`](docs/proofs.md) and
> [`docs/experiments.md`](docs/experiments.md)). None is claimed as magic; each is a testable hypothesis
> with a named ablation.

---

## Architecture at a Glance

```
┌───────────────────────────────────────────────────────────────────────────┐
│ PLANE 3: GOVERNANCE & SEALED VERIFICATION  (immutable to the model)       │
│  Deterministic Oracle (sandbox / SymPy / unit tests) · 4-tier splits      │
│  Anchor suite · Promotion gate · Provenance ledger · Atomic rollback      │
└──────────────────────────────▲───────────────────────┬───────────────────┘
                               │ Verify & Gate         │ Promote / Reject
┌──────────────────────────────┴───────────────────────▼───────────────────┐
│ PLANE 1: MODEL RUNTIME  (versioned & modular)                            │
│  Frozen 4B base (θ₀) · Composable skill-adapter archive · Harness (H_g)  │
│  Budgeted inference engine (search, repair, adaptive compute)             │
└──────────────────────────────▲───────────────────────┬───────────────────┘
                               │ Mutate                │ Trajectories & Telemetry
┌──────────────────────────────┴───────────────────────▼───────────────────┐
│ PLANE 2: EVOLUTION ENGINE  (governed operators)                          │
│  Discovery (Absolute Zero proposer + ZPD filter) · Search & SCoRe        │
│  O-LoRA training · Meta-controller (π_g) · Bounded harness synthesis     │
└───────────────────────────────────────────────────────────────────────────┘
```

Per generation $`g`$, five objects are tracked separately: weights/adapters $`\theta_g`$, context/harness $`H_g`$,
learning experiences $`\mathcal{E}_g`$ (with provenance), improvement policy $`\pi_g`$, and the independent
evaluator $`V_{\text{sealed}}`$. The model may propose edits to the first four; it can never read, edit, or
override the fifth. Full detail: [`docs/architecture.md`](docs/architecture.md).

**Objective.** Maximize verified generalization gain per unit compute, subject to non-regression:

$$
\max_{\pi_g,\, a_g,\, \Delta}\ \frac{R(\theta_g + \Delta\theta_g;\, D_{\text{promo}}) - R(\theta_g;\, D_{\text{promo}})}{C_g} \quad \text{s.t.} \quad R_j(\text{cand};\, D_{\text{anchor}}) \ge R_j(\text{parent};\, D_{\text{anchor}}) - \epsilon_j\ \forall j
$$

with a diversity floor and a synthetic-data cap (≥30% external + replay anchor in every update).
Maths: [`docs/mathematics.md`](docs/mathematics.md). Propositions & proof sketches: [`docs/proofs.md`](docs/proofs.md).

---

## Quickstart

```bash
git clone https://github.com/soggybiscuits02/TinyRSI.git
cd TinyRSI
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 1) Verify your hardware envelope (Kaggle T4×2 / P100 safe: FP16 + SDPA, no BF16/FA2)
python scripts/check_env.py

# 2) E0 — frozen baseline on anchor + promo_gate (no training)
python scripts/run_e0.py --config configs/base.yaml

# 3) One governed generation: diagnose → frontier mine & repair → O-LoRA train → gate → promote/rollback
python scripts/run_generation.py --config configs/base.yaml --gen 1

# 4) Tests
pytest -q
```

> **Hardware reality check (Kaggle):** T4 (sm_75) / P100 (sm_60) do **not** support native BF16 tensor
> cores or FlashAttention-2. Always use `torch.float16` + `attn_implementation="sdpa"` and 4-bit NF4
> (`bitsandbytes`) for the base model (~2.6 GB VRAM), leaving ~13 GB for KV-cache, batched rollouts, and
> O-LoRA gradients. See [`docs/kaggle_guide.md`](docs/kaggle_guide.md).

---

## Kaggle v0 Bootstrap

Create a Kaggle Notebook with **Accelerator: GPU T4 ×2 (or P100)** and **Internet: On**, then run
[`notebooks/kaggle_v0_bootstrap.ipynb`](notebooks/kaggle_v0_bootstrap.ipynb) cell-by-cell.
[`notebooks/kaggle_v0_bootstrap.py`](notebooks/kaggle_v0_bootstrap.py) is the canonical `# %%`
source; regenerate the notebook with `python scripts/build_kaggle_notebook.py`. It implements E0 → E3
in the highest-leverage verifiable domain —
**Algorithmic Python Synthesis & Repair**, anchored on MBPP (sanitized) with strict 4-tier zero-leakage splits:

| Split | Visibility | Purpose |
|-------|-----------|---------|
| `dev_diag` | Visible to proposer / controller | Diagnose errors, calibrate difficulty, mine frontier |
| `cand_select` | Scored internally per generation | Rank candidates within a cycle |
| `promo_gate` | Blind to training; queried once per candidate | Promote vs. rollback (rotating batches) |
| `sealed_final` | Locked until the run ends | Untouched generalization benchmark |
| `anchor` | Fixed foundational suite | Non-regression check every generation |

Every generation writes atomic per-generation artifacts (`adapters/`, `ledger.json`,
`experiences.jsonl`, bandit state) under `/kaggle/working/tinyrsi_state/`. **Caveat:** the v0 Kaggle
bootstrap cell currently initializes fresh state at kernel start and does not auto-load a previous
ledger; resuming across the 9–12 h session cap requires downloading those artifacts and restoring
them (automatic resume is not yet implemented).

**First-run checkpoints to watch** (from `ledger.json`):
1. **Discovery yield** — 20–40% of `dev_diag` in frontier or rescued by CE-SCoRe?
2. **Amortization gain** — does `promo_gate` greedy pass@1 rise after training on repaired traces?
3. **Anchor stability** — does O-LoRA keep `anchor` within ±2–4% of E0?
4. **Compute efficiency** — does $k=8$ justify 2× the rollout minutes of $k=4$?

### Programmatic Kaggle access

A project-local skill and REST helpers drive Kaggle kernels without the web UI:

- [`.opencode/skills/kaggle/SKILL.md`](.opencode/skills/kaggle/SKILL.md) — API reference, traps, and end-to-end workflow (auto-discovered by OpenCode).
- [`tools/kaggle/`](tools/kaggle/README.md) — dependency-free Node.js helpers: `kaggle-api.mjs` (`push` / `status` / `output` / `list`), `poll-and-get.mjs` (poll + fetch logs), and `gpu-notebook.ipynb` (GPU-check notebook).
- [`.opencode/opencode.json`](.opencode/opencode.json) — registers the experimental Kaggle MCP server (`https://www.kaggle.com/mcp`); it forwards `{env:KAGGLE_API_TOKEN}` only.

```bash
export KAGGLE_API_TOKEN="KGAT_..."   # never commit; or use ~/.kaggle/access_token
node tools/kaggle/kaggle-api.mjs push YOUR_USERNAME/gpu-check
node tools/kaggle/poll-and-get.mjs YOUR_USERNAME/gpu-check
```

The Kaggle MCP endpoint requires interactive OAuth; the REST helpers are the working automation path.
A GPU-check run verifies the execution path only — it produces no TinyRSI results.

---

## Experiment Matrix E0–E8

Strict single-variable escalation. Each stage must beat the previous at **matched total compute**
(generation + verification + training GPU-hours) before unlocking the next.

| Stage | Name | Isolated hypothesis | Pass criteria to advance |
|-------|------|---------------------|--------------------------|
| E0 | Frozen Baseline | Measure pass@1, pass@k, latency, calibration, anchor | Reproducible baseline + zero-leakage harness |
| E1 | Inference-Only | Does beam / THROW / LSE context evolution help at matched tokens? | $\Delta R>0$ vs. matched-token majority vote; scorer calibrated |
| E2 | Grounded Task Discovery | Can an Absolute Zero proposer generate executable, ZPD-calibrated tasks? | Validity >85%; solver pass rate 20–80% |
| E3 | Verified Self-Training + Ratchet | Does verified SFT + V-STaR/SCoRe + replay beat unfiltered synthetic SFT? | Significant `promo_gate` gain, zero anchor regression |
| E4 | Meta-Controller ⭐ | Does learned $\pi_g$ beat best fixed/random schedules at equal GPU-hours? | Higher score-vs-GPU-hours curve on fresh task families |
| E5 | RLVR Arms | GRPO vs. Dr. GRPO vs. DAPO vs. GSPO (≥3 seeds) | Consistent multi-seed gain, no length hacking |
| E6 | Triadic & Modular Archive | Do Proposer/Critic adapters + DGM branching delay the 4B plateau? | Outperforms monolithic overwrite over 10+ generations |
| E7 | Frontier Branches | SEAL nested edits, LESS/dshap attribution, bounded 4B SELFWRITE port | Separate publishable ablations, never mixed blindly |
| E8 | Cross-Family Transfer | Does the controller transfer to a second model family (SmolLM3-3B / Gemma-3-4B)? | Gains persist across families at matched budget |

Full protocol, metrics, and statistics: [`docs/experiments.md`](docs/experiments.md) ·
Benchmarks & reporting standards: [`docs/benchmarks.md`](docs/benchmarks.md).

---

## Repository Structure

```
TinyRSI/
├── .opencode/                # project skill (kaggle) + MCP config
├── configs/                  # domains · arms (GRPO/DAPO/…) · controllers
├── docs/                     # architecture · mathematics · proofs · benchmarks · governance · roadmap
├── paper/                    # LaTeX litepaper (main.tex + references.bib)
├── src/tinyrsi/
│   ├── models/               # frozen base · adapter archive · registry
│   ├── evolution/            # task_discovery · context_evolution · meta_controller
│   ├── reasoning/            # search · adaptive_compute · calibration
│   ├── verification/         # deterministic_oracle · learned_verifiers · integrity
│   ├── training/             # data_curation · sft_dpo · rlvr · O-LoRA
│   ├── evaluation/           # splits · regression · stats (paired bootstrap CIs)
│   └── governance/           # host_controller · promotion · rollback · ledger
├── notebooks/                # Kaggle v0 bootstrap (runnable)
├── scripts/                  # check_env · run_e0 · run_generation
├── tools/kaggle/             # Kaggle REST helpers + GPU-check notebook
├── tests/                    # oracle · splits · governance · Kaggle tooling tests
├── data/splits/              # 4-tier split manifests (hashed, versioned)
├── examples/                 # example ledger / experiences
└── experiments/              # per-stage run configs & results
```

Python/PyTorch handles training and experimentation. Rust is introduced **only** where profiling proves a
bottleneck (sandboxing, parallel AST/test execution, dedup/telemetry) — not up front.

---

## Documentation

| Doc | Contents |
|-----|----------|
| [`docs/breakthroughs.md`](docs/breakthroughs.md) | Four falsifiable mechanisms (ARDIV, O-LoRA, Fisher+CE-SCoRe, Meta-RSI) |
| [`docs/architecture.md`](docs/architecture.md) | 3 planes, 5 tracked objects, module map, data flow |
| [`docs/mathematics.md`](docs/mathematics.md) | Objective, Fisher frontier, O-LoRA penalty, UCB update, ARDIV formalism |
| [`docs/proofs.md`](docs/proofs.md) | Propositions P1–P6 with proof sketches, assumptions, falsification tests |
| [`docs/benchmarks.md`](docs/benchmarks.md) | Benchmark suite, metrics, reporting standards, leakage controls |
| [`docs/experiments.md`](docs/experiments.md) | E0–E8 protocol, ablations, statistics, compute-matched baselines |
| [`docs/governance.md`](docs/governance.md) | Promotion gate, rollback, provenance, anti-collapse safeguards |
| [`docs/literature_map.md`](docs/literature_map.md) | Paper-by-paper evidence map (what each paper does / does not establish) |
| [`docs/kaggle_guide.md`](docs/kaggle_guide.md) | T4/P100 engineering: FP16+SDPA, NF4, dual-GPU split, atomic checkpoints |
| [`docs/roadmap.md`](docs/roadmap.md) | Phased roadmap v0 → E8, milestones, decision gates |

---

## Paper (LaTeX Litepaper)

A self-contained litepaper with formal statements, proofs, and benchmark tables lives in [`paper/`](paper/):

```bash
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
# or: make
```

- `paper/main.tex` — full litepaper (abstract, method, theory, experiments, limitations)
- `paper/references.bib` — curated bibliography (LSE, Absolute Zero, SEAL, SELFWRITE, DGM, STaR, V-STaR, SCoRe, GRPO family, QLoRA, MAD/collapse, …)

---

## Governance & Safety

- **The model never grades its own promotion.** Promotion requires the deterministic oracle + a fresh
  `promo_gate` batch + anchor non-regression. Learned verifiers are advisory only.
- **External anchor is mandatory.** ≥30% verified external + replay data in every weight update;
  synthetic-data ratio is monitored per generation.
- **Multi-seed RL.** Never promote an RL-trained policy off a single lucky seed.
- **Compute-matched comparisons.** Always plot *performance vs. total GPU-hours*, not accuracy per round.
- **Full provenance.** Every prompt, rollout, seed, and checkpoint is logged in `ledger.sqlite` / `ledger.json`
  for instant rollback. See [`docs/governance.md`](docs/governance.md).

---

## Roadmap

- **v0 (now):** Repo skeleton + docs + Kaggle bootstrap; E0–E3 on MBPP-anchored code repair.
- **v0.1:** ARDIV differential task evolution + dynamic multi-adapter routing (Phase 2).
- **v0.2:** E4 meta-controller benchmark vs. fixed/random schedules.
- **v1:** E5 RLVR arms, E6 triadic archive, E8 cross-family transfer.
- **Research branches (separate ablations):** SEAL-style nested updates, LESS/dshap attribution, bounded SELFWRITE port at 4B.

See [`docs/roadmap.md`](docs/roadmap.md) for milestones and decision gates.

---

## Contributing

Issues and PRs are welcome. Please:
1. Keep changes single-variable where possible (one operator / one config at a time).
2. Add or update tests under `tests/` and docs under `docs/`.
3. Never modify the sealed evaluator or promotion rules from model-facing code.
4. Report results as *score vs. total GPU-hours* with paired CIs.

---

## Citation

```bibtex
@misc{tinyrsi2026,
  title   = {TinyRSI: A Governed Compounding Intelligence Ratchet for Recursive Self-Improvement at 3--4B Scale},
  author  = {TinyRSI Contributors},
  year    = {2026},
  note    = {Research prototype. See paper/main.tex for the litepaper.}
}
```

---

## License

Apache-2.0 — see [`LICENSE`](LICENSE). Model weights remain subject to their upstream licenses
(e.g., Qwen3-4B Apache-2.0; Gemma-3-4B under Gemma Terms of Use — review before distribution/modification).

---

*One final principle: do not confuse a system that keeps changing with a system that keeps getting better.
The latter is the actual research problem — and the only one TinyRSI claims to solve.*
