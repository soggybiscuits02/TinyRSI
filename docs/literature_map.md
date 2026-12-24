# TinyRSI Literature Map

> Paper-by-paper evidence map: what each line of work **does** establish, and what it does **not**
> establish for TinyRSI. This prevents the common error of stacking methods whose evidence doesn't
> transfer to 3–4B scale. arXiv IDs are given where known; verify before citing in the paper.

---

## A. Actual Recursive Self-Evolution (highest priority)

| Paper | What it establishes | What it does NOT establish | TinyRSI use |
|-------|---------------------|---------------------------|-------------|
| **Learning to Self-Evolve (LSE), 2026** | A 4B model can learn to improve its *context* via improvement-based RL + tree-guided evolution (Qwen3-4B) | Recursive *weight/training-algorithm* improvement | E1/E4 context-evolution arm; closest 4B reproduction target |
| **Self-Adapting LMs (SEAL), 2025** | Model generates its own fine-tuning data + weight-update instructions; RL trains the self-editing policy | General autonomous 3–4B RSI (headline settings are task-specific) | E7 frontier branch (nested edits) |
| **SELFWRITE / Recursive Self-Editing, 2026** | Model-authored low-rank weight edits tested in a bounded loop (+1.45 held-out avg@4 after 5 gens) | 3–4B viability — reported at **Qwen3.8-27B** | E7 branch; a 4B port is *original* work, not established |
| **Darwin Gödel Machine (DGM), 2025** | Evolving archive of candidate agents; retains successful variants, explores branches | Small-LM weight self-modification per se | E6 archive/branching design |
| **Gödel Agent, 2025** | Self-referential agent modifying its own logic/behavior | Stable small-scale RSI (exploratory) | Inspiration for bounded harness synthesis only |
| **MetaRSI-v1** | Data/harness/model operators + meta-policy revising their schedule | 4B-scale validation | Closest prior art for the controller — novelty must be *narrower* than "unified controller" |
| **R³** | Model improves editor/improver + solver | 3–4B scale (reported at 27B) | Triadic co-evolution design (E6) |
| **RSI-Env** | Continuing model+harness updates under external host controller; gains coexist with regressions | Monotonic improvement | Governance/host-controller design; promotion cannot assume monotonicity |

**Implication:** The broad "choose among data/harness/model updates" idea has close prior art.
TinyRSI's contribution must be the *narrow, measurable* claim: learned operator selection beats
fixed schedules at 4B under fixed compute, on fresh tasks, without regressions.

---

## B. Autonomous Task / Experience Generation

| Paper | Establishes | Does not establish | TinyRSI use |
|-------|-------------|--------------------|-------------|
| **Absolute Zero, 2025** (arXiv:2505.03335) | Model proposes + solves verifiable coding tasks; executor grounds rewards; **+5.7 pts on Qwen2.5-3B-Coder, plateaued earlier than larger models** | Self-validating task generation (executor is fixed & crucial); open-ended general RSI | E2 task discovery; the early-plateau warning motivates B3/B4 |
| **Self-Instruct, 2022** | Bootstrapped instruction generation | Verified quality without filtering | Baseline proposer (unfiltered control) |
| **WizardLM / Evol-Instruct, 2023** | Task complexity evolution | Difficulty calibration to the solver | Compositional mutation operator (B3) |
| **Self-Improving Transformers, 2025** | Progressive training on harder self-generated examples | — | Curriculum design |
| **LLMs Can Self-Improve, 2022** | High-confidence self-labeling + fine-tuning | Reliability at 3–4B without verification | Confidence-filtering baseline |
| **Interactive Demonstrations, 2024** | Smaller models learn from interactive correction | — | Repair-trace format (CE-SCoRe) |

---

## C. Learning from Errors & Self-Correction

| Paper | Establishes | TinyRSI use |
|-------|-------------|-------------|
| **STaR, 2022** (2203.14465) | Bootstrapping via successful rationales | Verified-success SFT (E3) |
| **SPIN, 2024** | Self-play vs. previous generations | Preference-pair generation |
| **V-STaR, 2024** | Correct + incorrect outputs train a verifier via preference optimization | Verifier training + DPO pairs (advisory verifier) |
| **SCoRe, 2024** | On-policy multi-turn RL for self-correction; offline corrections mismatch test-time distribution | CE-SCoRe on-policy repair (B3) |
| **ReST-MCTS\*, 2024** | Tree search + process rewards → better trajectories | Search-guided data collection (E1/E3) |
| **Self-Rewarding LMs, 2024** | Iterative generator+judge improvement — **at 70B** | Cautionary: does not establish 3–4B self-judging |
| **Quiet-STaR, 2024** | Internal rationales before token prediction | Optional auxiliary objective |
| **Self-Taught Lookahead, 2025** | Self-generated lookahead improves value estimation | Search scoring auxiliary |

---

## D. Verification, Reward Models & Oversight

| Paper | Establishes | TinyRSI use |
|-------|-------------|-------------|
| **Let's Verify Step by Step, 2023** (2305.20050) | Process supervision > outcome-only | Process-critic design (E6) |
| **Math-Shepherd, 2024** | Automatic process-level supervision | PRM data generation |
| **Small LMs Need Strong Verifiers, 2024** | Weak self-verifiers systematically misjudge corrections | **Core motivation for ARDIV (B1)** |
| **ProcessBench, 2024** | Earliest-error-step benchmark | Critic evaluation |
| **Helping or Herding? (RM ensembles), 2023** | Ensembles mitigate but don't eliminate reward hacking | Multi-evaluator checks |
| **PRIME, 2025** | Process rewards from rollouts + outcome labels | Learned verifier (advisory) |

**Design rule:** deterministic verification (execution/tests/equivalence) + learned verification
(advisory) + independent evaluation (sealed) — three separate channels, never conflated.

---

## E. RL & Policy Optimization

| Paper | Establishes | TinyRSI use |
|-------|-------------|-------------|
| **DeepSeekMath / GRPO, 2024** (2402.03300) | Group-relative policy optimization | E5 baseline arm |
| **DeepSeek-R1, 2025** | Large-scale RLVR; distillation into smaller models | Cold-start + distillation recipe reference |
| **DAPO, 2025** | Dynamic sampling, decoupled clipping | E5 arm (once pipeline works) |
| **Dr. GRPO, 2025** | Removes response-length optimization bias | E5 length-bias control arm |
| **GSPO, 2025** | Sequence-level policy optimization | E5 arm |
| **Kimi k1.5, 2025** | Long-context RL, partial rollouts | Sampling design reference |
| **RLVR for Small Search Agents** | Small-model RL is reward-design-sensitive; sparse exact-match alone is poor at 0.8B | Reward-design caution for E5 |

**Rule:** GRPO / Dr. GRPO / DAPO / GSPO are *alternative* arms — never merged into one untested loss.

---

## F. Test-Time Reasoning & Adaptive Compute

| Paper | Establishes | TinyRSI use |
|-------|-------------|-------------|
| **Scaling Test-Time Compute Optimally, 2024** | Compute-optimal allocation across problems | Difficulty estimator (E1) |
| **s1, 2025** | Budget forcing for reasoning length | Adaptive budget control |
| **Beam Search as Test-Time Self-Distillation, 2026** | Counterfactual-context log-odds scoring; training-free; 0.8B–7B | E1 search arm; ratchet source trajectories |
| **Adaptive Test-Time Compute Allocation, 2026** | Constrained optimization for per-problem budgets | Budget allocator |
| **THROW, 2026** | Selective BoN + beam combination | E1 selective-search arm |
| **More Test-Time Compute Can Hurt, 2026** | Noisy scores → wider search can *reduce* accuracy | Calibration guard: scorer reliability gates search width |

---

## G. Data, Curriculum & Prompt Optimization

| Paper | Establishes | TinyRSI use |
|-------|-------------|-------------|
| **DoReMi, 2023** | Learned domain weights | Data-mixture weighting |
| **LESS, 2024** | Gradient-similarity example selection | Data curation (E7 attribution) |
| **Textbooks Are All You Need, 2023** | High-quality synthetic data helps small models | External-anchor data quality bar |
| **Promptbreeder, 2023/24** | Evolving prompts + mutation instructions | Harness evolution (bounded) |
| **OPRO, 2023** | LLM-as-optimizer with score history | Prompt optimization baseline |
| **TextGrad, 2024** | Textual gradients for compound systems | Harness gradient signal |
| **GEPA, 2025** (2507.19457) | Reflective evolution + Pareto selection | Context evolution (E1/E4) |

---

## H. Efficient Training & Systems

| Technique | Establishes | TinyRSI use |
|-----------|-------------|-------------|
| **QLoRA, 2023** (2305.14314) | 4-bit base + adapters; large memory savings | v0 default trainer |
| **LoRA, 2021** | Low-rank adaptation | Adapter format |
| **DoRA, 2024** | Magnitude/direction decomposition | Comparative backend |
| **LoRA+, 2024** | Separate LRs for $A$/$B$ | Comparative backend |
| **GaLore, 2024** | Memory-efficient full-param gradients | Later full-update experiment |
| **LoftQ, 2023** | Joint quant + LoRA init | Initialization ablation |
| **FlashAttention-2, 2023** | Memory-efficient attention | **Not usable on T4/P100** — use SDPA/FP16 |
| **PagedAttention, 2023** | KV-cache management | Serving optimization (post-v0) |
| **AWQ / SmoothQuant** | Quantization schemes | Serving experiments (post-v0) |
| **Speculative Decoding, 2022** | Draft-model acceleration | Inference speedup (post-v0) |

---

## I. Failure Literature (must incorporate)

| Paper | Finding | TinyRSI safeguard |
|-------|---------|-------------------|
| **Curse of Recursion, 2023** | Recursive training loses distribution tails | External anchor + synthetic cap |
| **Self-Consuming GMs Go MAD, 2023** | Quality/diversity decay without fresh data | Diversity tracking + replay |
| **Helping or Herding?, 2023** | Reward hacking persists under ensembles | Sealed gate + deterministic oracle |
| **Meta-analysis of verifiable self-improvement (55 studies)** | Positive average gains; prediction intervals include losses; no clear acceleration from more rounds | Compute-matched, CI-gated promotion; no monotonicity assumption |

---

## Reading Order (first 12)

1. Learning to Self-Evolve (2603.18620) · 2. Absolute Zero (2505.03335) · 3. SEAL (2506.10943) ·
4. STaR (2203.14465) · 5. V-STaR (2402.06457) · 6. SCoRe (2409.12917) · 7. ReST-MCTS* (2406.03816) ·
8. Let's Verify Step by Step (2305.20050) · 9. GEPA (2507.19457) · 10. DeepSeekMath/GRPO (2402.03300) ·
11. QLoRA (2305.14314) · 12. Recursive Self-Editing (2611.29513)

> **Scope note:** This is a focused, high-yield literature map — not an exhaustive systematic review
> of all arXiv/Google Scholar. Claims in the paper must cite primary sources, not this map.
