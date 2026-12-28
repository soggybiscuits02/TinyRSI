# TinyRSI Mathematics

> Formalism for the governed ratchet. Notation is shared with `docs/proofs.md` and `paper/main.tex`.
> All quantities are defined so they can be computed from the ledger — no unmeasurable terms.

---

## 1. State & Notation

| Symbol | Meaning |
|--------|---------|
| $`\theta_g`$ | Model state at generation $`g`$ (frozen base $`\theta_0`$ + promoted adapter set) |
| $`H_g`$ | Harness state: prompts, memory, decoding, search parameters, tool schemas |
| $`\mathcal{E}_g`$ | Experience pool: tasks, traces, failures, corrections with provenance |
| $`\pi_g`$ | Improvement policy (meta-controller) at generation $`g`$ |
| $`V_{\text{sealed}}`$ | Independent evaluator: oracle + splits + gate (immutable) |
| $`D_{\text{dev}}, D_{\text{sel}}, D_{\text{promo}}, D_{\text{sealed}}, D_{\text{anchor}}`$ | The 4-tier splits + anchor suite |
| $`R(\theta; D)`$ | Performance (e.g., greedy pass@1) of $`\theta`$ on distribution $`D`$ |
| $`C_g`$ | Total compute of generation $`g`$ in GPU-minutes (generation + verification + training) |
| $`a_g \in \mathcal{A}`$ | Operator selected at generation $`g`$ |

Operator set:
$`\mathcal{A} = \{\text{CONTEXT\_EDIT}, \text{TASK\_GEN}, \text{SEARCH\_DISTILL}, \text{SFT\_REPLAY}, \text{VST\_DPO}, \text{RLVR\_ARM}, \text{STOP}\}`$.

---

## 2. The Optimization Objective

At generation $`g`$, the controller selects $`a_g \sim \pi_g(\cdot \mid s_g)`$ and an intervention
$`\Delta(\theta_g, H_g)`$ to maximize **verified generalization gain per unit compute**:

$$
\max_{\pi_g,\; a_g,\; \Delta}\quad
\frac{R(\theta_g+\Delta\theta_g,\; H_g+\Delta H_g;\; D_{\text{promo}}) \;-\; R(\theta_g,\; H_g;\; D_{\text{promo}})}{C_g}
$$

subject to:

$$
\begin{aligned}
\text{(Non-regression)}\quad & R_j(\text{cand}; D_{\text{anchor}}) \ge R_j(\text{parent}; D_{\text{anchor}}) - \epsilon_j \quad \forall j,\\
\text{(Diversity floor)}\quad & \text{Diversity}(\mathcal{E}_g) \ge \tau_{\text{div}},\\
\text{(Synthetic cap)}\quad & \frac{|\mathcal{E}_g^{\text{synth}}|}{|\mathcal{E}_g^{\text{total}}|} \le \rho_{\max}, \qquad \rho_{\max} \le 0.7,\\
\text{(External anchor)}\quad & \frac{|\mathcal{E}_g^{\text{ext+replay}}|}{|\mathcal{E}_g^{\text{total}}|} \ge 0.3.
\end{aligned}
$$

**Why a ratio, not raw gain?** A system that gains +0.5 points for 10 GPU-hours is worse than one that
gains +0.4 points for 1 GPU-hour. However, a single $`\Delta R / C`$ ratio is noisy when gains are tiny —
TinyRSI therefore reports the full **score-vs-GPU-hours curve** (area under curve) as the primary
comparison, with $`\Delta R/C`$ as a secondary diagnostic (see `docs/benchmarks.md`).

---

## 3. Fisher Frontier (Breakthrough 3)

For a binary verifiable reward $`r \in \{0,1\}`$ with success probability $`p(x)`$ on task $`x`$,
the Bernoulli Fisher information w.r.t. the natural parameter $`\eta = \mathrm{logit}\ p`$ equals
the reward variance, while w.r.t. the mean parameter $`p`$ it is $`1/(p(1-p))`$:

$$
\mathcal{I}(\eta) = \operatorname{Var}(r) = p(x)\,(1-p(x)),
\qquad \mathcal{I}(p)=\frac{1}{p(1-p)},
\qquad \max_{p} \mathcal{I}(\eta) = \tfrac14 \ \text{at}\ p=\tfrac12.
$$

For a REINFORCE score-function estimator with score $g$ and constant baseline $b$,
$\operatorname{Var}((r-b)g\mid x)=p(1-p)\|g\|^2$: the natural-parameter Fisher information
(reward variance) governs gradient SNR.

Tasks with $p\approx 1$ (mastered) or $p\approx 0$ (impossible) carry ~zero gradient signal.
With $K$ rollouts, $\hat p(x) = \frac1K\sum_k r_k(x)$, and utility:

$$
U(x) \;=\; \hat p(x)\,(1-\hat p(x)) \;\cdot\; \bigl(1 - \text{sim}(x, \mathcal{E}_{\text{archive}})\bigr),
$$

where $\text{sim}$ is an embedding/AST similarity to the experience archive (novelty term).
Training weight for a verified success on a frontier task:

$$
w(x) = 1 + 4\,\hat p(x)(1-\hat p(x)) \;\in\; [1, 2], \quad \text{peaking at } \hat p = \tfrac12.
$$

**Compositional mutation rule.** When a task cluster crosses $\hat p > 0.85$, synthesize harder variants
by composing two mastered sub-skills or tightening constraints (time/edge-case complexity), keeping the
solver on the $p \approx 0.5$ ridge (Zone of Proximal Development).

---

## 4. ARDIV: Differential Falsification (Breakthrough 1)

For each task, maintain:
- $f_{\text{ref}}$: naive reference solver (brute force, $O(2^N)$/$O(N^3)$) + structural invariants,
- $f_{\text{fast}}$: candidate fast solution,
- $\mathcal{X}_{\text{fuzz}}$: adversarial + random input generator (100+ inputs, $N \le 6$ for brute-force tractability).

**Differential test:**

$$
\forall x \in \mathcal{X}_{\text{fuzz}}:\quad f_{\text{ref}}(x) \stackrel{?}{=} f_{\text{fast}}(x).
$$

Any $x^* \in \mathcal{X}_{\text{fuzz}}$ with $f_{\text{ref}}(x^*) \ne f_{\text{fast}}(x^*)$ is a
**deterministic counterexample** — a zero-hallucination failure signal requiring no learned judge.
The counterexample $x^*$ plus the execution trace feeds CE-SCoRe repair (Section 5).

**Anti-self-deception safeguards:**
1. $f_{\text{ref}}$ anchored against human-written unit tests on seed problems.
2. $f_{\text{ref}}$ generated independently from $f_{\text{fast}}$ at high diversity (separate prompts/seeds).
3. Promotion requires passing the untouched `promo_gate` (human-written tests, never seen in generation).

---

## 5. CE-SCoRe: Counterexample-Guided Repair (Breakthrough 3)

For a failed rollout $(x, y_{\text{fail}}, \text{err})$ with counterexample $x^*$:

$$
y_{\text{fix}} \sim \pi_\theta(\cdot \mid x, y_{\text{fail}}, \text{err}, x^*), \qquad
\text{accept iff } V_{\text{oracle}}(y_{\text{fix}}) = \text{PASS}.
$$

Accepted repairs yield **two** training examples:
1. **Amortized solution:** $(x \to y_{\text{fix}})$ — distills search into pass@1.
2. **Self-correction trace:** $(x, y_{\text{fail}}, \text{err} \to y_{\text{fix}})$ — teaches recovery
   under the model's *own* rollout distribution (on-policy, per SCoRe).

---

## 6. O-LoRA: Orthogonal Skill-Subspace Penalty (Breakthrough 2)

Frozen base $\theta_0$; each skill $i$ is a low-rank update $\Delta W_i = B_i A_i$ with $A_i \in \mathbb{R}^{r \times d}$,
$B_i \in \mathbb{R}^{d \times r}$, $r = 8$ by default. For new adapter $A_k$ given promoted $\{A_1,\dots,A_{k-1}\}$:

$$
\mathcal{L}_{\text{total}} \;=\; \mathcal{L}_{\text{task}}(A_k, B_k) \;+\; \lambda_{\text{orth}} \sum_{i=1}^{k-1} \bigl\| A_i A_k^\top \bigr\|_F^2,
\qquad \lambda_{\text{orth}} = 0.05 \text{ (v0 default)}.
$$

**Inference-time composition (top-$m$ routing):**

$$
\theta_{\text{eff}} \;=\; \theta_0 + \sum_{i \in \text{TopK}} \alpha_i\, \Delta W_i,
\qquad \alpha_i \ge 0,\ \sum_i \alpha_i = 1,
$$

with routing weights from task-embedding similarity. VRAM cost stays at 4B; *effective* knowledge scales
with archive size. A rank-8 adapter is ~15–25 MB on disk.

**Interference intuition.** If $A_k$ is exactly orthogonal to all $A_i$ ($i<k$) in the input-subspace
(row-space) sense — i.e. $A_i A_k^\top \approx 0$ — then to first order the gradient update for skill $k$
does not move weights in directions used by prior skills — the formal statement and its limits are
Proposition P2 in `docs/proofs.md`. The rows of $A$ span the input subspace each skill writes to, so
row-space orthogonality (an $O(r^2)$ Gram matrix) is the cheap, implementable form of the penalty.

---

## 7. Meta-Controller: UCB Bandit (Breakthrough 4)

State vector (compact, computable from diagnostics):

$$
s_g = [\text{pass@1},\ \text{pass@k gap},\ \text{frontier density},\ \text{adapter count},\ \text{anchor drift}].
$$

UCB selection over operators $\mathcal{A}$:

$$
a_g = \arg\max_{a \in \mathcal{A}} \left[ \hat\mu_a + c\sqrt{\frac{\log(t+1)}{n_a}} \right],
\qquad c = 0.5 \text{ (v0)},
$$

where $\hat\mu_a$ is the running mean of observed rewards $r = \Delta R_{\text{promo}} / C_g$
(negative for rejected candidates: $r = -0.005 \cdot C_g$ in v0), $n_a$ is the pull count.
Every operator is explored at least once before exploitation. The contextual upgrade (LinUCB / learned
policy) is an E4 ablation once sufficient generation trajectories exist.

**Bounded harness synthesis (Level 2).** Mutations to prompt templates, search parameters, and mutation
rules are stored as versioned JSON/AST configs. A mutated harness must beat its parent on `cand_select`
at matched tokens before entering the main loop. Mutations touching the evaluator/gate are rejected
by construction (no write path exists).

---

## 8. Promotion Gate (Statistical Decision Rule)

A candidate is promoted iff **all** hold:

$$
\begin{aligned}
& \text{(i)}\quad \text{paired bootstrap 95\% CI lower bound of } \Delta R_{\text{promo}} > 0,\\
& \text{(ii)}\quad R_{\text{anchor}}(\text{cand}) \ge R_{\text{anchor}}(\text{parent}) - \epsilon_{\text{anchor}},\quad \epsilon_{\text{anchor}} = 0.04,\\
& \text{(iii)}\quad \text{Diversity}(\mathcal{E}_g) \ge \tau_{\text{div}},\\
& \text{(iv)}\quad \text{synthetic ratio} \le \rho_{\max},\\
& \text{(v)}\quad \text{external+replay ratio} \ge \beta_{\min}\quad (0.3).
\end{aligned}
$$

Otherwise: rollback. The gate is queried **once per candidate** on a fresh, rotating `promo_gate` batch
to limit adaptive overfitting to the gate itself.

---

## 9. Anti-Collapse Bounds

**Synthetic-data accumulation.** If each generation adds synthetic fraction $\rho$ and retains external
anchor fraction $\ge 1-\rho_{\max}$, the external mass never vanishes geometrically — the standard
MAD/collapse failure mode requires *replacing* real data with synthetic data, which the cap forbids.
Diversity is tracked behaviorally (distinct-$n$, embedding dispersion, pass@k tail mass), not just by count.

**Forgetting bound (informal).** With orthogonal penalty $\lambda_{\text{orth}}$ and anchor replay
fraction $\ge 0.3$, anchor drift per generation is bounded by the projection of $\Delta W_k$ onto prior
skill subspaces plus replay correction — measured empirically as `anchor drift` in $s_g$ and gated at
$\epsilon_{\text{anchor}}$. See Proposition P4.

---

## 10. Compute Accounting

$$
C_g = C_g^{\text{gen}} + C_g^{\text{verify}} + C_g^{\text{train}} + C_g^{\text{eval}} \quad \text{(GPU-minutes)}.
$$

All phases are timed in the ledger. Comparisons across systems use **matched total $C$** and report
score-vs-$C$ curves. Token counts are reported alongside GPU-minutes for inference-only (E1) comparisons.
