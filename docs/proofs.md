# TinyRSI Formal Propositions & Proof Sketches

> **Epistemic status — read this first.** The statements below are *propositions under explicit
> assumptions*, with proof sketches, not established theorems. Each ships with a falsification test:
> a concrete experiment that would refute it. TinyRSI treats every breakthrough mechanism as a
> testable hypothesis. Where a claim depends on empirical facts (e.g., "small verifiers are weak"),
> we cite the literature rather than proving it from first principles.

Notation follows `docs/mathematics.md`.

---

## P1 — Fisher Frontier Optimality (Breakthrough 3)

**Claim.** For binary verifiable rewards, expected gradient signal per unit compute is maximized
by tasks with $p(x) \approx \tfrac12$, and vanishes as $p \to 0$ or $p \to 1$.

**Assumptions.**
- (A1) Reward $r \sim \text{Bernoulli}(p(x))$ per rollout, i.i.d. across rollouts.
- (A2) Policy-gradient / SFT signal magnitude is monotone in reward variance (standard for
  REINFORCE-style estimators; for SFT, interpreted as *label information*: a task with $p=1$
  provides no new information beyond what the model already produces).

**Proof sketch.** For Bernoulli rewards, the Fisher information w.r.t. the *mean* parameter $p$ is
$\mathcal{I}(p)=1/(p(1-p))$, while w.r.t. the *natural* (log-odds) parameter $\eta=\operatorname{logit}(p)$
it is $\mathcal{I}(\eta)=p(1-p)$. The reward variance is also $\operatorname{Var}(r)=p(1-p)$,
maximized at $p=\tfrac12$ with value $\tfrac14$, and $\to 0$ at the boundaries. For a REINFORCE
score-function estimator with score $g$ and any constant baseline $b$,
$\operatorname{Var}((r-b)g\mid x)=p(1-p)\|g\|^2$, exactly the Bernoulli reward variance. Hence, per
rollout, frontier tasks carry maximal gradient SNR; mastered/impossible tasks carry ~none. The
novelty factor $(1-\text{sim}(x,\mathcal{E}_{\text{archive}}))$ in $U(x)$ is a heuristic diversity
correction, not part of the Fisher claim. ∎ (sketch)

**Falsification test.** At matched GPU-minutes, Fisher-filtered training (keep $0<\hat p<1$, weight
$1+4\hat p(1-\hat p)$) vs. uniform training on all verified tasks: if uniform $\ge$ Fisher on
`promo_gate` gain, P1's practical relevance is refuted (even if the math holds).

---

## P2 — Orthogonal Interference Reduction (Breakthrough 2)

**Claim (P2′ — corrected).** Let $\Delta W_i=B_iA_i$ with $A_i\in\mathbb{R}^{r\times d_{\text{in}}}$,
$B_i\in\mathbb{R}^{d_{\text{out}}\times r}$. (a) If $A_iA_k^\top=0$, then
$\langle\Delta W_i,\Delta W_k\rangle_F=0$ for all $B_i,B_k$ (exact weight-space orthogonality).
(b) With the soft penalty $\|A_iA_k^\top\|_F$,
$|\langle\Delta W_i,\Delta W_k\rangle_F|\le \|B_i\|_F\|B_k\|_F\|A_iA_k^\top\|_F$.
(c) Weight-update orthogonality does *not* by itself imply zero first-order loss interference
unless the prior-loss gradient $G_i=\nabla_W\mathcal{L}_i$ is controlled.

**Proof sketch.** By cyclicity of the trace,
$\langle B_iA_i,B_kA_k\rangle_F=\operatorname{tr}(A_i^\top B_i^\top B_kA_k)
=\operatorname{tr}((A_iA_k^\top)(B_k^\top B_i))$, which is zero when $A_iA_k^\top=0$ for any $B$
factors. Cauchy–Schwarz and $\|B_i^\top B_k\|_F\le\|B_i\|_F\|B_k\|_F$ give (b). The first-order
loss change is $\Delta\mathcal{L}_i\approx\langle G_i,\Delta W_k\rangle_F$; $G_i$ is not generally
parallel to $\Delta W_i$, so exact update orthogonality is a weight-space non-overlap statement, not
a no-forgetting guarantee. ∎

**Limits (honest).** Row-space orthogonality in $A$-space does not control output-space ($B$) overlap,
nonlinearities, or shared MLP blocks, and it does not zero loss interference for arbitrary gradients.
P2′ is a *reduction* claim (update overlap bounded by the penalty), not a no-forgetting guarantee.

**Falsification test.** Across 10 sequential skill updates: O-LoRA + archive routing retains >95% of
baseline anchor scores while sequential QLoRA (no penalty, monolithic) degrades. If O-LoRA $\approx$
QLoRA on anchor retention, P2 is refuted in practice.

---

## P3 — ARDIV Soundness: Counterexamples Are Ground Truth (Breakthrough 1)

**Claim.** If $f_{\text{ref}}$ is correct on the fuzz domain and $f_{\text{ref}}(x^*) \ne f_{\text{fast}}(x^*)$,
then $f_{\text{fast}}$ is incorrect on $x^*$ — with no learned judge involved.

**Assumptions.**
- (A1) $f_{\text{ref}}$ implements the specification correctly on $\mathcal{X}_{\text{fuzz}}$
  (anchored by human-written unit tests on seed problems).
- (A2) $f_{\text{ref}}$ and $f_{\text{fast}}$ are compared on identical inputs with deterministic execution.

**Proof sketch.** By (A1), $f_{\text{ref}}(x^*)$ is the specification-correct output. By (A2), the
comparison is exact. Mismatch therefore entails $f_{\text{fast}}(x^*)$ differs from the correct output.
This is the computational-asymmetry argument: *checking* (running a brute-force oracle on small inputs)
is vastly cheaper than *inventing* the fast algorithm, and unlike semantic self-judging it has no
hallucination channel. ∎

**Failure mode (the real risk).** If $f_{\text{ref}}$ shares a bug with $f_{\text{fast}}$ (common-mode
failure from self-generation), P3's conclusion is unsound. Mitigations: independent generation of
$f_{\text{ref}}$, anchoring to human tests, and the untouched `promo_gate` as final arbiter.

**Falsification test.** ARDIV + counterexample repair vs. pass@$k$ majority voting and 4B self-critique
on unseen `promo_gate` tasks. If self-critique $\ge$ ARDIV, the asymmetry advantage is refuted at 4B scale.

---

## P4 — Anchor Non-Regression Under Replay + Orthogonality (Anti-Collapse)

**Claim.** With external anchor replay fraction $\ge 0.3$ in every update and orthogonal penalty
$\lambda_{\text{orth}} > 0$, anchor drift per generation is bounded and empirically gateable at
$\epsilon_{\text{anchor}} = 0.04$.

**Assumptions.**
- (A1) Anchor suite $D_{\text{anchor}}$ is fixed and disjoint from training data.
- (A2) Replay examples are verified-correct (oracle-labeled), not self-labeled.
- (A3) Training is SFT/DPO on the mixed batch (no adversarial distribution shift within a generation).

**Proof sketch.** Decompose drift into (i) interference from new-skill directions (bounded via P2's
Cauchy–Schwarz residual) and (ii) distribution shift toward synthetic data (bounded by the synthetic
cap $\rho_{\max}$: at most $\rho_{\max}$ of each batch can pull the policy away from the anchor
distribution, while $\ge 0.3$ of the batch actively pulls *toward* verified external data).
Neither term is zero in general — hence the claim is a *bound + gate*, not a guarantee: the promotion
gate measures realized drift and rejects candidates exceeding $\epsilon_{\text{anchor}}$. ∎ (sketch)

**Empirical status note.** In the full v3 run, Gen 1 had an empty adapter archive, so
$\lambda_{\text{orth}}\equiv0$; its anchor drift (0.733 → 0.667) is therefore not a test of P4's
orthogonality term (it reflects overfitting ~52 examples at LR $1.5\times10^{-4}$ with
canonical-only replay). Phase 1.5b adds $\lambda_{\text{base}}$, on-policy replay, lower LR, and
retention-aware epoch selection; that verification run is pending.

**Falsification test.** Track `anchor drift` across generations with/without replay and with/without
$\lambda_{\text{orth}}$ on a non-empty archive. If drift is identical across ablations, the mechanism
is inert and should be removed.

---

## P5 — UCB Controller Regret (Breakthrough 4)

**Claim.** The UCB meta-controller achieves sublinear regret against the best fixed operator schedule
under stationary operator rewards.

**Assumptions.**
- (A1) Each operator $a$ yields i.i.d. rewards $r_a \sim$ sub-Gaussian with fixed mean $\mu_a$
  (stationarity — *strong* assumption; in practice rewards drift as the model improves).
- (A2) Rewards are observed without delay after each generation.

**Proof sketch.** Standard UCB1 analysis (Auer et al.): cumulative regret
$R_T = O\!\left(\sqrt{T \log T}\right)$ vs. the best fixed arm. TinyRSI uses $c=0.5$ and
reward $r = \Delta R_{\text{promo}}/C_g$ (negative for rejections). ∎

**Limits (honest).** Non-stationarity (the whole point of RSI is that the system changes) violates (A1).
P5 therefore justifies UCB as a *reasonable default*, not an optimal controller. The contextual upgrade
(LinUCB over $s_g$) and learned policies are E4 ablations; the falsification test is empirical.

**Falsification test.** Learned $\pi_g$ vs. best fixed round-robin vs. random bandit at equal GPU-hours
across multiple domains. If fixed $\ge$ learned, the meta-controller contribution is refuted.

---

## P6 — Promotion Gate Soundness (Governance)

**Claim.** If the gate requires (i) paired-bootstrap CI lower bound $>0$ on $\Delta R_{\text{promo}}$,
(ii) anchor non-regression within $\epsilon_{\text{anchor}}$, (iii) diversity/synthetic caps, and
(iv) the external+replay floor, then promoted checkpoints improve generalization with controlled
regression risk — *provided* the `promo_gate` batch is fresh per candidate, sufficiently powered,
and the evaluator is immutable.

**Assumptions.**
- (A1) `promo_gate` batches are drawn fresh (rotating) and disjoint from all training/selection data.
- (A2) The evaluator process is outside model control (separate process, no write path).
- (A3) Paired bootstrap assumptions (exchangeability of paired differences) approximately hold.

**Proof sketch.** (i) controls false-positive promotion from sampling noise; (ii) bounds capability
regression on the foundational suite; (iii) blocks mode-collapse pathways (MAD) that would otherwise
pass accuracy gates while destroying diversity. Fresh batches (A1) limit adaptive overfitting to the
gate; immutability (A2) blocks reward hacking of the evaluator itself. The conjunction is a
*defense-in-depth* argument: each condition closes a distinct failure mode documented in the
self-training-collapse literature. **Power limit:** with paired binary outcomes and ~16%
discordance, a one-sided 2.5% gate needs $n\approx170$ tasks to detect an ~8.6 pp effect at 80%
power; $n\approx43$ only detects ~17 pp (see `docs/breakthroughs.md` §6). Freshness plus soundness
does not rescue an underpowered gate. ∎ (sketch)

**Falsification test.** Audit promoted checkpoints on `sealed_final` at run end: if promoted gains
do not replicate on sealed data, the gate is overfitting/leaking and P6 fails in practice.

---

## Summary Table

| Prop | Mechanism | Type | Key assumption | Falsification test |
|------|-----------|------|----------------|--------------------|
| P1 | Fisher Frontier | Math + empirical | Reward variance ∝ signal | Fisher vs. uniform at matched compute |
| P2 | O-LoRA | Math (first-order) + empirical | Low-rank factorization | 10-skill sequential retention >95% |
| P3 | ARDIV | Soundness (conditional) | $f_{\text{ref}}$ correct & independent | ARDIV vs. self-critique / majority vote |
| P4 | Anchor bound | Bound + gate | Verified replay, fixed anchor | Drift ablation (replay × $\lambda_{\text{orth}}$) |
| P5 | UCB controller | Regret (stationary) | Stationary rewards | Learned vs. fixed/random schedules |
| P6 | Promotion gate | Defense-in-depth | Fresh gate batches, immutable evaluator | Sealed-final replication audit |

> **What is NOT claimed:** that these mechanisms compose into "flawless" or unbounded self-improvement.
> Each proposition is narrow, conditional, and refutable — which is precisely what makes the programme
> scientific rather than speculative.
