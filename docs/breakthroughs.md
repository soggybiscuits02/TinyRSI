# Four Breakthrough Hypotheses (Falsifiable)

> Treat these as research mechanisms, not magic. Each attacks one hard limit and has an
> explicit ablation. Formal statements live in [`mathematics.md`](mathematics.md) and
> [`proofs.md`](proofs.md) (P1–P6). v0 implements B2–B4 on MBPP; B1 (ARDIV) has a Tier 0
> reference implementation under `src/tinyrsi/ardiv_compose/` and is the Phase 2 VMAC pilot target.
>
> Phase 1.5 status: full v3 (`RUN_GENERATIONS=3`, kernelId 154835226) reached the 12 h Kaggle
> session cap (`cancelAcknowledged`) during Gen 3 after Gen 2 completed. **No generation was
> promoted** — both completed generations passed G3–G5 but failed G1 (`ci_low > 0`: Gen 1 `+0.0698`,
> CI `[-0.0465, +0.186]` on N=43; Gen 2 `-0.0952` on N=42) and G2 (anchor 0.733 → 0.667 / 0.600).
> No RSI result is claimed. Phase 1.5b remediation is implemented (on-policy greedy replay,
> LR 5e-5 / wd 0.1 / `lam_base` drift penalty, retention-aware epoch selection, 170/85-task promo
> batches without burning a batch on E0, non-thinking Stage C repair, k=4 only, mined-artifact
> cache); a 1-generation Kaggle verification run is next. Phase 2 (VMAC) and Phase 3 (TTAC) stay
> paused until G1–G5 pass.

Throwing more RL rounds or prompt tricks at a single 3–4B checkpoint will not pass the
three physical bottlenecks in [`README.md`](../README.md#the-three-hard-limits).

---

## B1 — Computational-Asymmetry Verification (ARDIV)

**Attacks:** Hard Limit 1 (weak 4B self-verifiers).

A 4B model is bad at *semantic* judgment. Checking an invariant or comparing a fast algorithm
to a naive brute-force oracle on small inputs ($N \le 6$) is vastly easier than inventing the
optimal algorithm.

**Dual-representation check**

1. **Naive reference / property oracle:** dead-simple $O(2^N)$ or $O(N^3)$ `ref_solve(x)` plus
   structural invariants (types, conservation, monotonicity, bounds) and `fuzz_input(seed)`.
2. **Fast target:** candidate `fast_solve(x)`.
3. **Differential falsification:** run both on 100+ fuzzed inputs. If
   `ref_solve(x*) != fast_solve(x*)`, the counterexample $x^*$ is deterministic.

**Anti-self-deception:** self-written `ref_solve` can share bugs with `fast_solve`. Therefore:
(a) anchor `ref_solve` against known unit tests on seed problems; (b) generate `ref_solve`
independently at high diversity; (c) every promoted checkpoint must still pass untouched
human-written `promo_gate`.

**Falsification:** ARDIV + counterexample repair vs `pass@k` majority vote and 4B self-critique
on unseen `promo_gate` coding/math. **Status:** Tier 0 reference implementation complete
(`src/tinyrsi/ardiv_compose/` — deterministic generators, oracle + fuzz/reference verification,
SHA-256 manifest hashing, 14/14 tests); Phase 2 VMAC pilot runs it on 0.6B/1.7B before any 4B escalation.

---

## B2 — Orthogonal Skill-Subspace Factorization (O-LoRA + Dynamic Composition)

**Attacks:** Hard Limit 2 (capacity & autophagy).

Treat frozen $\theta_0$ as an immutable kernel. New skills are rank-$r$ adapters in near-orthogonal
subspaces. Given prior $\{A_1,\ldots,A_{k-1}\}$ with $\Delta W_i = B_i A_i$:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{task}}(A_k, B_k) + \lambda_{\text{orth}} \sum_{i=1}^{k-1} \|A_i^\top A_k\|_F^2$$

- Near-zero interference: `dynamic_programming` does not overwrite `syntax_formatting`.
- Super-4B *archive* at 4B VRAM: rank-8 LoRA ≈ 15–25 MB; 50+ adapters on disk; compose
  Top-$m$ at inference: $\theta_{\text{eff}} = \theta_0 + \sum_{i\in\mathrm{TopK}} \alpha_i \Delta W_i$.

**Falsification:** 10 sequential skill updates — O-LoRA + routing retains >95% of E0 anchor
while sequential QLoRA degrades. **Status:** O-LoRA train in v0 (`src/tinyrsi/training/sft_dpo/olora.py`;
orthogonal_penalty + completion-only loss masking fixed); Top-$k$ routing is Phase 2.

**Code:** `src/tinyrsi/training/sft_dpo/olora.py`

---

## B3 — Max-Fisher Frontier + Counterexample-Guided SCoRe

**Attacks:** Hard Limit 3 (self-play plateau).

Binary verifiable reward $r\in\{0,1\}$ has Fisher information $p(1-p)$. Mastered ($p\approx 1$)
and impossible ($p\approx 0$) tasks give zero gradient. Learning peaks at ZPD $p\approx 0.5$.

$$U(x)=\hat p(x)\bigl(1-\hat p(x)\bigr)\cdot\bigl(1-\mathrm{sim}(x,E_{\mathrm{archive}})\bigr)$$

1. Sample $K=4$–$8$ rollouts; drop $p=0$ and $p=1$ from gradient updates; spend search/repair
   only on $0<\hat p<1$.
2. When a cluster crosses $\hat p>0.85$, compose two mastered sub-skills or tighten constraints
   so the solver stays on the $p\approx 0.5$ ridge.
3. **CE-SCoRe:** feed failing trace + $x^*$ back on-policy. If `oracle(y_fix)==PASS`, train
   both $x\to y_{\mathrm{fix}}$ (amortize to pass@1) and
   $(x,y_{\mathrm{fail}},\mathrm{err})\to y_{\mathrm{fix}}$ (self-correction).

**Falsification:** matched GPU-minutes — Fisher+CE-SCoRe vs uniform verified SFT on `promo_gate`.
**Status:** mining + repair in v0; compositional mutation is Phase 2. Diagnostic confirmed
GC-training peak VRAM (8,361 MB reserved < 15.64 GB T4) with no OOM.

**Code:** `src/tinyrsi/evolution/task_discovery/frontier.py`

---

## B4 — Two-Level Meta-RSI (UCB Bandit + Bounded Harness Evolution)

Turns self-training into RSI: improve *how* we improve.

**Level 1 — $\pi_g$ (contextual bandit).** State
$s_g=[\mathrm{pass@1},\,\mathrm{pass@}k\ \mathrm{gap},\,\mathrm{frontier\ density},\,\mathrm{adapter\ count},\,\mathrm{anchor\ drift}]$.
Operators (full library; v0 uses two compute arms):

| Operator | Role |
|----------|------|
| `OP_FRONTIER_DISCOVERY` | Mutate/compose tasks to replenish $p\approx 0.5$ pool |
| `OP_SEARCH_AND_REPAIR` | Inference + CE-SCoRe on frontier |
| `OP_ORTHO_TRAIN` | Orthogonal LoRA skill adapter |
| `OP_CONTEXT_EVOLVE` | LSE/GEPA mutation of prompts & heuristics |
| `OP_CONSOLIDATE_OR_STOP` | Merge non-conflicting adapters or halt |

v0 arms: `FISHER_REPAIR_OLORA` ($k=4$) vs `DEEP_K8_REPAIR_OLORA` ($k=8$), updated by
$\Delta R_{\mathrm{promo}}/\mathrm{GPU\text{-}min}$ minus a penalty on rejected candidates.
(Phase 1.5b retires the $k=8$ arm after v3 Gen 2 spent ~6 h mining with worse anchor/promo
outcomes; the bandit runs the single $k=4$ arm until a promotion is proven.)

**Level 2 — Bounded harness synthesis.** Mutations of prompt templates, search params, and
task-mutation rules as versioned JSON/AST. **Never** the evaluator or gate. A mutated harness
must beat the parent on `cand_select` at matched tokens.

**Falsification:** learned $\pi_g$ vs best fixed round-robin at equal Kaggle GPU-hours, multiple
domains. **Status:** UCB Level 1 in v0; Level 2 after E4.

**Code:** `src/tinyrsi/evolution/meta_controller/bandit.py`

---

## Mapping to experiments

| Mechanism | First stage that tests it |
|-----------|---------------------------|
| B3 Fisher + CE-SCoRe | E3 |
| B2 O-LoRA (no routing yet) | E3 / E6 |
| B4 UCB vs fixed | E4 |
| B1 ARDIV | Tier 0 reference done; Phase 2 / E2+ VMAC pilot |
| B2 Top-$k$ routing | Phase 2 / E6 |
| TTAC (test-time adaptation) | Phase 3 knockout (after VMAC replicates) |

---

## Appendix — Architectural flaws identified & fixed (this session)

| # | Module | Flaw | Impact | Fix |
|---|--------|------|--------|-----|
| A1 | `training/sft_dpo/olora.py` | Completion-loss masking used `min(len(p_ids), len(f_ids))`; when the prompt alone exceeded `max_seq_len`, every completion token was masked → **zero loss** for long/truncated examples. | Silent under-training on long sequences (exactly the hard cases that need most signal). | Skip examples where `len(f_ids) <= len(p_ids)`; otherwise mask exactly `len(p_ids)` prompt tokens. |
| A2 | `training/sft_dpo/olora.py` + `docs/mathematics.md` §6 | Docs stated column-space $\|A_i^\top A_k\|_F^2$ ($O(d^2)$) but code computes row-space $\|A_i A_k^\top\|_F^2$ ($O(r^2)$) — dimension mismatch between claim and implementation. | Documented penalty did not match the trained penalty; interference claim under-specified. | Reconciled docs to row-space / input-subspace orthogonality ($\|A_i A_k^\top\|_F^2$), matching the cheap implemented form; clarified in code + P2 proof sketch. |
| A3 | `governance/host_controller.py` | `evaluate_gate` enforced G1–G4 only; **G5 (external replay ≥ 0.3) had no parameter and was never checked**. | Promotions could proceed with synthetic-only batches, violating the anti-collapse rule. | Added `external_replay_ratio` and `external_min` (default 0.3) parameters; gate now enforces all five G1–G5 conditions. |

