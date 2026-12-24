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

**Proof sketch.** The Fisher information of a Bernoulli family w.r.t. any smooth reparameterization
through $p$ is $\mathcal{I}(p) = 1/(p(1-p))$ for the natural parameter, and the *variance* of the
reward (the quantity governing gradient SNR in score-function estimators) is $p(1-p)$, maximized at
$p=\tfrac12$ with value $\tfrac14$, and $\to 0$ at the boundaries. Hence, per rollout, frontier tasks
carry maximal learning signal; mastered/impossible tasks carry ~none. The novelty factor
$(1-\text{sim}(x,\mathcal{E}_{\text{archive}}))$ in $U(x)$ is a heuristic diversity correction, not
part of the Fisher claim. ∎ (sketch)

**Falsification test.** At matched GPU-minutes, Fisher-filtered training (keep $0<\hat p<1$, weight
$1+4\hat p(1-\hat p)$) vs. uniform training on all verified tasks: if uniform $\ge$ Fisher on
`promo_gate` gain, P1's practical relevance is refuted (even if the math holds).

---

## P2 — Orthogonal Interference Reduction (Breakthrough 2)

**Claim.** If a new adapter's $A_k$ is exactly orthogonal to all prior $A_i$ ($i<k$), then the
first-order change in prior-skill loss from training skill $k$ is zero.

**Assumptions.**
- (A1) LoRA update $\Delta W_i = B_i A_i$; loss $\mathcal{L}_i$ smooth in $\Delta W_i$.
- (A2) First-order Taylor expansion around the pre-update weights.

**Proof sketch.** First-order change: $\Delta \mathcal{L}_i \approx \langle \nabla_{\Delta W_i}\mathcal{L}_i,\ \Delta W_k \rangle_F$.
With $\Delta W_k = B_k A_k$ and $\Delta W_i = B_i A_i$, the inner product factors through
$A_i^\top (\cdot) A_k$-type terms; exact orthogonality $A_i^\top A_k = 0$ kills the leading term
under the standard low-rank factorization (the $B$ factors contribute only higher-order / cross terms
in the exact statement — hence "first-order" and "reduction," not elimination).
The penalty $\lambda_{\text{orth}}\sum_i \|A_i^\top A_k\|_F^2$ is the soft version: it bounds the
residual inner product by $\|A_i^\top A_k\|_F \cdot \|\nabla \mathcal{L}_i\|_F$ (Cauchy–Schwarz),
so driving the penalty down drives interference down. ∎ (sketch)

**Limits (honest).** Orthogonality in $A$-space does not guarantee orthogonality in full weight space
($B$ factors, nonlinearities, shared MLP blocks). P2 is a *reduction* claim, not a no-forgetting guarantee.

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

**Falsification test.** Track `anchor drift` across generations with/without replay and with/without
$\lambda_{\text{orth}}$. If drift is identical across ablations, the mechanism is inert and should be removed.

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
(ii) anchor non-regression within $\epsilon_{\text{anchor}}$, and (iii) diversity/synthetic caps,
then promoted checkpoints improve generalization with controlled regression risk — *provided* the
`promo_gate` batch is fresh per candidate and the evaluator is immutable.

**Assumptions.**
- (A1) `promo_gate` batches are drawn fresh (rotating) and disjoint from all training/selection data.
- (A2) The evaluator process is outside model control (separate process, no write path).
- (A3) Paired bootstrap assumptions (exchangeability of paired differences) approximately hold.

**Proof sketch.** (i) controls false-positive promotion from sampling noise; (ii) bounds capability
regression on the foundational suite; (iii) blocks mode-collapse pathways (MAD) that would otherwise
pass accuracy gates while destroying diversity. Fresh batches (A1) limit adaptive overfitting to the
gate; immutability (A2) blocks reward hacking of the evaluator itself. The conjunction is a
*defense-in-depth* argument: each condition closes a distinct failure mode documented in the
self-training-collapse literature. ∎ (sketch)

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
