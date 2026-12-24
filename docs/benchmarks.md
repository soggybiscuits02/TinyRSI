# TinyRSI Benchmarks & Reporting Standards

> How TinyRSI measures "better" — and how it avoids fooling itself.

---

## 1. Benchmark Suite (v0)

### Primary domain: Algorithmic Python Synthesis & Repair

| Benchmark | Role in TinyRSI | Verification |
|-----------|-----------------|--------------|
| **MBPP (sanitized)** | v0 anchor domain: 4-tier splits (`dev_diag` / `cand_select` / `promo_gate` / `sealed_final`) + `anchor` subset | Sandboxed unit-test execution (subprocess, timeout) |
| **EvalPlus (MBPP+ / HumanEval+)** | E3+ robustness check: harder, more diverse tests on the same problem families | Extended unit tests |
| **HumanEval** | Cross-check generalization (different problem distribution) | Unit tests |

### Secondary domain (E4+): Competition Math

| Benchmark | Role | Verification |
|-----------|------|--------------|
| **GSM8K** | Math reasoning transfer | Exact-answer match |
| **MATH (subset)** | Harder math, SymPy equivalence | Symbolic equivalence (SymPy) |
| **ProcessBench** | Process-critic quality (earliest-error detection) | Human-labeled step errors |

### Foundational anchor suite (non-regression, every generation)

A fixed, immutable subset covering: instruction following, basic code correctness, math exact-answer,
and output-format compliance. Sized to run in <5 GPU-minutes on Kaggle T4 so it can gate *every*
candidate. Any capability $j$ regressing beyond $\epsilon_j$ blocks promotion.

---

## 2. Metrics

| Metric | Definition | Why it matters |
|--------|------------|----------------|
| **pass@1 (greedy)** | Fraction solved with greedy decoding | Actual single-shot capability; primary $R$ |
| **pass@$k$** | Fraction solved in $k$ samples | Latent capability; pass@1↔pass@$k$ gap diagnoses search headroom |
| **$\Delta R_{\text{promo}}$** | Paired gain on fresh `promo_gate` batch | Promotion signal (with CI, not point estimate) |
| **Anchor drift** | $R_{\text{anchor}}(\text{parent}) - R_{\text{anchor}}(\text{cand})$ | Forgetting / regression detector |
| **$\Delta R / C$** | Gain per GPU-minute | Compute efficiency (secondary; see §4) |
| **Score-vs-GPU-hours AUC** | Area under performance-vs-total-compute curve | **Primary** cross-system comparison |
| **Discovery yield** | % of `dev_diag` in frontier ($0<\hat p<1$) or repaired | Health of B3 mechanism |
| **Task validity rate** | % of proposed tasks passing oracle validity | Health of E2 task discovery |
| **Diversity** | distinct-$n$, embedding dispersion, pass@$k$ tail mass | Anti-collapse (MAD) monitor |
| **Synthetic ratio** | $|\mathcal{E}^{\text{synth}}|/|\mathcal{E}^{\text{total}}|$ | Anti-collapse cap ($\le 0.7$) |
| **Calibration (ECE)** | Expected calibration error of scorer/verifier | "More compute can hurt" guard for E1 |
| **Tokens / GPU-min per improvement** | Cost-normalized efficiency | Inference & training efficiency |

---

## 3. Leakage Controls (the 4-Tier Split)

| Split | Visible to | Used for | Leakage rule |
|-------|-----------|----------|--------------|
| `dev_diag` | Proposer, context editor, controller | Diagnose, calibrate difficulty, mine frontier | May be trained on (verified only) |
| `cand_select` | Internal per-generation ranking | Choose among candidates *within* a cycle | Never used for promotion decisions |
| `promo_gate` | Gate only (blind to training) | Promote vs. rollback, **once per candidate**, fresh rotating batches | Never trained on; never used for selection |
| `sealed_final` | Nobody until run end | Final untouched generalization audit | Never used to guide *any* choice |
| `anchor` | Gate (fixed) | Non-regression check | Never trained on |

**Adaptive-overfitting guard:** a repeatedly queried hidden benchmark is not truly untouched — even
without seeing questions, the system adapts to feedback. Hence: fresh rotating `promo_gate` batches,
one query per candidate, and a `sealed_final` that is opened exactly once.

Split manifests are **hashed and versioned** (`data/splits/*.json` + SHA-256 in the ledger).
Any overlap between tiers fails CI (`tests/test_splits.py`).

---

## 4. Reporting Standards

1. **Always plot performance vs. total GPU-hours** (generation + verification + training + eval),
   not accuracy per round. Round counts hide cost differences between $k=4$ and $k=8$ rollouts.
2. **Paired evaluations with confidence intervals.** Report bootstrap 95% CIs on $\Delta R$;
   promotion requires CI lower bound $> 0$. Point estimates alone never promote.
3. **Multiple seeds for finalists.** Especially RLVR (E5): ≥3 training/sampling seeds; never promote
   off a single lucky run. Small-model RL variance is high.
4. **Compute-matched baselines.** Every claim compares against the best fixed/random schedule and
   the previous stage at *equal total compute*.
5. **Regression disclosure.** Report anchor drift and per-capability deltas alongside gains.
   A gain with a hidden regression is not a gain.
6. **Negative results are results.** Rejected candidates, failed ablations, and refuted propositions
   are logged in the ledger and reported. The falsification tests in `docs/proofs.md` are part of
   the benchmark protocol.

---

## 5. v0 Expected Ranges (Pilot Targets, Not Claims)

These are *pilot targets* for the first Kaggle runs — hypotheses to test, not promised results:

| Quantity | Pilot target | If missed, diagnose |
|----------|--------------|---------------------|
| E0 baseline pass@1 (MBPP anchor) | Measure first; no target | — (baseline is the reference) |
| Discovery yield | 20–40% frontier/repaired | Enable thinking-on-demand in repair; check task difficulty calibration |
| Amortization gain ($\Delta R_{\text{promo}}$) | $>0$ with CI $>0$ by gen 3 | Check repair acceptance rate; check replay ratio |
| Anchor stability | Within ±2–4% of E0 | Increase $\lambda_{\text{orth}}$; increase replay fraction |
| $k=8$ vs $k=4$ efficiency | $k=8$ must justify 2× rollout cost | Drop to $k=4$; controller should learn this via UCB |

---

## 6. Reproducibility Checklist

- [ ] Base checkpoint ID + revision pinned (`configs/base.yaml`)
- [ ] Tokenizer, sampling params, and harness version logged per generation
- [ ] Split manifest hashes recorded in ledger
- [ ] All seeds recorded (sampling, training, split construction)
- [ ] GPU type, VRAM, quantization, attention backend recorded (`scripts/check_env.py` output)
- [ ] Ledger + adapter archive checkpointed atomically per generation
- [ ] `sealed_final` opened exactly once, at run end, with audit log entry
