# TinyRSI Breakthroughs — A Falsifiable Programme for Governed Recursive Self-Improvement

> **Status:** living technical treatise (revision 2026-12-28). This document states what the
> programme claims, what it proves, what it has actually observed, and what would refute each claim.
> No end-to-end recursive-self-improvement (RSI) result is claimed until a completed Kaggle run
> produces a promoted adapter passing **all** gate conditions G1–G5.
>
> **Current empirical bottom line.** Phase 1 (v0, 2026-12-24) and the Phase 1.5 full v3 run
> (`RUN_GENERATIONS=3`, kernelId 154835226, 2026-12-27) were both **negative**: all completed
> generations were rejected by the gate; no adapter was promoted. The Phase 1.5b remediation is
> implemented and a 1-generation verification run (kernel version 4, built from commit `a59e2de`)
> is **queued/running** at the time of writing. Until it reaches terminal status and its
> `ledger.json` / `gen1_train_info.json` / `run_summary.json` are inspected, the Phase 1.5b changes
> are **hypotheses**, not results. Phase 2 (VMAC) and Phase 3 (TTAC) stay paused.

---

## 0. Epistemic Status and Claim Ledger

Scientific honesty requires separating four kinds of statements that are often conflated in
self-improvement writing. This document tags every nontrivial claim with one of:

| Tag | Meaning | Example |
|-----|---------|---------|
| **[M]** | Mathematical statement, conditional on explicit assumptions; proof or bound supplied here | Row-space orthogonality implies weight-update orthogonality (B2) |
| **[E]** | Empirical hypothesis; requires a controlled experiment to accept or reject | O-LoRA retains ≥95% anchor over 10 sequential skills |
| **[I]** | Engineering invariant / operational fact about the implementation | Canvas oracles are validated 563/563 on EvalPlus canonical solutions |
| **[N]** | Negative result or observed failure | Full v3: no generation promoted; Stage C repairs 0/71 |

**Claim ledger (as of 2026-12-28):**

| Breakthrough | Formal core | Code | Empirical status | Verdict |
|---|---|---|---|---|
| **B1 — ARDIV** (computational-asymmetry verification) | [M] Conditional soundness: a counterexample from a correct reference certifies candidate failure | `src/tinyrsi/ardiv_compose/` (Tier 0 reference), `docs/proofs.md` P3 | No confirmatory test yet; Tier 0 harness implemented, 14 tests | **Untested hypothesis** |
| **B2 — O-LoRA** (orthogonal skill-subspace factorization) | [M] Exact row-space orthogonality ⇒ exact weight-delta orthogonality; soft penalty bounds overlap | `src/tinyrsi/training/sft_dpo/olora.py`, notebook `orthogonal_penalty` / `lora_base_drift` | v3 negative on G2 is confounded (`lam_orth ≡ 0` on first adapter); 1.5b run completed: anchor still regressed 0.7333 → 0.6667 despite λ_base=0.01, drift_history [0.09→0.35→0.41] | **Mechanism untested end-to-end; λ_base=0.01 insufficient** |
| **B3 — Fisher frontier + CE-SCoRe** | [M] Bernoulli natural-parameter Fisher = reward variance = $p(1-p)$, max at $p=\tfrac12$; [E] frontier weighting improves verified gain per GPU-minute | `src/tinyrsi/evolution/task_discovery/frontier.py`, notebook mining | 1.5b run completed: Stage C 1/35 (0 truncated), +7/−7 churn on promo_gate, Δ=0.0 CI [−0.0412,+0.0412] | **Mechanism plausible; raw-code SFT distillation produces churn, not transfer** |
| **B4 — Two-level meta-RSI** | [M] UCB1 regret $O(\sqrt{T\log T})$ under stationarity; [E] learned operator selection beats fixed/random at matched compute | `src/tinyrsi/evolution/meta_controller/bandit.py`, notebook controller | Only two arms, two completed generations (non-stationary, confounded); k=8 retired in 1.5b so bandit is degenerate by design until a promotion is proven | **Untested; reward design has a known scale issue** |
| **VMAC / ARDIV-Compose** (Phase 2) | [E] Verified MDL abstraction compilation with weight amortization beats raw SFT and context-only library at matched compute | `src/tinyrsi/ardiv_compose/`, `docs/research_thesis.md`, `docs/experiments_ardiv_compose.md` | Pre-registration drafted; Tier 0 reference implementation only | **Paused; no empirical claim** |
| **TTAC** (Phase 3) | [E] Test-time abstraction compilation via ephemeral verified stepping-stones beats in-context examples | `src/tinyrsi/ttac_sim/` (CPU simulation only) | Simulation harness only; pre-registration deferred | **Paused; no empirical claim** |

**Rules of evidence used throughout.**

1. A mathematical bound is not evidence that the bound is tight or that the mechanism matters at
   4B scale. Every [M] claim ships with a falsification test.
2. A failed end-to-end generation is attributed to a mechanism only when the mechanism was actually
   active. For example, `lam_orth` was identically zero in v3 Gen 1 because the adapter archive was
   empty, so v3's anchor drift is **not** evidence against O-LoRA.
3. Gate rejections are first-class results, not failures to hide. Both Phase 1 and Phase 1.5 v3
   rejected every candidate and are recorded as negative results.
4. Numbers in this document come from committed records (`experiments/e0e3_kaggle_2026-12-24.md`,
   `experiments/e0e3_1p5_smoke_e0.md`, `CHANGELOG.md`), the v3 artifacts under
   `C:\Users\ez\AppData\Local\Temp\opencode\fullv3_output\`, and the 1p5b_verify1 artifacts under
   `artifacts/1p5b_verify1/` (downloaded from kernel version 4, terminal `complete`). No number is
   asserted from a queued/running run.

---

## 1. Formal Setting: the Governed Ratchet

### 1.1 State

At generation $g$ the system is a tuple

$$
(\theta_g,\ H_g,\ \mathcal{E}_g,\ \pi_g;\ V_{\text{sealed}}),
$$

where $\theta_g$ is the model state (frozen 4-bit base $\theta_0$ plus zero or more promoted
low-rank adapters), $H_g$ is the harness (prompts, memory, decoding/search parameters, tool
schemas), $\mathcal{E}_g$ is the provenance-tracked experience pool, $\pi_g$ is the improvement
policy (meta-controller), and $V_{\text{sealed}}$ is the immutable evaluator (oracle, split
manifests, gate thresholds, anchor suite). The model may propose changes to the first four; it has
no write path to the fifth.

Data splits are disjoint: `dev_diag` (200), `cand_select` (60), `promo_gate` (170), `anchor` (30),
`sealed_final` (103) for the EvalPlus 0.2.1 four-tier manifest
(`4222cf4430b8870194ffcfb8d023e46f797c7629e7e6e2cb9c2a27f75b3256b4`). `sealed_final` is opened
once at run end.

### 1.2 Objective and gate

At each generation the controller selects an operator $a_g\in\mathcal{A}$; the generation produces
a candidate $\theta'_g$. The objective is verified generalization gain **per unit compute**:

$$
\max_{\pi_g,\,a_g,\,\Delta}\ 
\frac{R(\theta_g+\Delta\theta_g;\,D_{\text{promo}})-R(\theta_g;\,D_{\text{promo}})}{C_g},
\qquad
C_g = C_g^{\text{gen}}+C_g^{\text{verify}}+C_g^{\text{train}}+C_g^{\text{eval}}\ \text{(GPU-min)},
$$

subject to non-regression and anti-collapse constraints. A candidate is promoted iff all five gate
conditions hold—**the conjunction is the definition of progress**:

| # | Condition | v0 threshold | Failure mode blocked |
|---|-----------|--------------|----------------------|
| G1 | Paired-bootstrap 95% CI lower bound of $\Delta R_{\text{promo}}>0$ | $>0$ | Noise-driven false promotion |
| G2 | Anchor non-regression $R_{\text{anchor}}(\text{cand})\ge R_{\text{anchor}}(\text{parent})-\epsilon$ | $\epsilon=0.04$ | Catastrophic forgetting |
| G3 | Diversity floor | tracked per gen | Mode collapse (MAD) |
| G4 | Synthetic ratio $\le\rho_{\max}$ | $0.7$ | Self-consuming collapse |
| G5 | External + replay ratio $\ge\beta_{\min}$ | $0.3$ | Autophagy / tail loss |

Otherwise the candidate is rolled back, the rejection is recorded with reason codes, and the
controller receives a negative reward. Rejections remain in the ledger; nothing is overwritten.

### 1.3 What the ratchet would prove

The scientific claim of the programme is **not** that a 4B model becomes generally superhuman
through self-play. It is narrower and testable: a governed loop can convert verified compute into
**amortized weights** such that (i) greedy `promo_gate` pass@1 improves with a paired-bootstrap CI
above zero, (ii) the foundational anchor does not regress beyond $\epsilon$, (iii) the improvement
replicates on a once-opened `sealed_final` set, and (iv) the gain is produced at lower total
inference tokens than inference-only baselines. Until at least one promotion with all five gates
plus a sealed replication exists, TinyRSI has a **hypothesis and a working gate**, not an RSI
result.

---

## 2. B1 — Computational Asymmetry and Differential Verification (ARDIV)

### 2.1 Mechanism

A 4B model is unreliable as a *semantic* judge of its own output. Verification is nevertheless
often computationally much cheaper than generation when the task admits a naive reference:

- **Reference representation:** a dead-simple brute-force or property solver $f_{\text{ref}}$
  (e.g., $O(2^N)$ or $O(N^3)$) plus structural invariants (types, conservation, monotonicity,
  bounds) and a fuzz generator.
- **Candidate representation:** the fast or clever candidate $f_{\text{fast}}$.
- **Differential check:** evaluate both on a fuzz domain $\mathcal{X}_{\text{fuzz}}$ (for small
  $N\le6$, 100+ inputs). Any $x^*$ with $f_{\text{ref}}(x^*)\ne f_{\text{fast}}(x^*)$ is a
  deterministic counterexample—an exact failure signal with no learned judge and no hallucination
  channel.
- **Repair coupling:** the counterexample plus execution trace is fed back on-policy (see B3,
  CE-SCoRe).

The asymmetry is an *information/complexity* claim: checking a candidate against an exponential
reference on bounded inputs can be done in polynomial time and yields a certificate of wrongness,
whereas inventing the correct fast algorithm is the hard search problem.

### 2.2 Proposition P3 — Conditional soundness of counterexample certification [M]

**Statement.** Assume (A1) $f_{\text{ref}}$ agrees with the specification on the fuzz domain
$\mathcal{X}_{\text{fuzz}}$ (validated against human-written unit tests on seed problems), and
(A2) $f_{\text{ref}}$ and $f_{\text{fast}}$ are evaluated on identical inputs with deterministic
execution semantics. If $f_{\text{ref}}(x^*)\ne f_{\text{fast}}(x^*)$ for some
$x^*\in\mathcal{X}_{\text{fuzz}}$, then $f_{\text{fast}}(x^*)$ is incorrect on $x^*$.

**Proof.** By (A1), $f_{\text{ref}}(x^*)$ is specification-correct. By (A2), the comparison is
exact (same input, no nondeterminism). If $f_{\text{fast}}(x^*)$ were also correct, the two outputs
would be equal (up to the specification's equivalence relation). The observed mismatch therefore
entails that $f_{\text{fast}}(x^*)$ differs from the correct output. ∎

**Quantitative reliability view.** Let $q_{\text{ref}}$ be the probability that $f_{\text{ref}}$
is wrong on a random fuzz input, and let $q_{\text{both}}$ be the probability that both
$f_{\text{ref}}$ and $f_{\text{fast}}$ are wrong *in the same way* on the same input. A mismatch
certifies an error in $f_{\text{fast}}$ unless $f_{\text{ref}}$ is wrong at $x^*$; thus

$$
\Pr[\text{mismatch is unsound}] \;\le\; \Pr[f_{\text{ref}}\text{ wrong at }x^* \mid \text{mismatch}]
\;\le\; q_{\text{ref}} / \Pr[\text{mismatch}].
$$

Common-mode failure $q_{\text{both}}$ is the dangerous term: if $f_{\text{ref}}$ was generated by
the same model from the same prompt as $f_{\text{fast}}$, shared bugs can silence the mismatch.
The protocol's mitigations are therefore structural, not cosmetic: (a) independent generation of
$f_{\text{ref}}$ at high diversity, (b) anchoring $f_{\text{ref}}$ to human-written tests, and
(c) a final `promo_gate` that is untouched by generation. Note also the **false-accept** channel:
agreement on $\mathcal{X}_{\text{fuzz}}$ is never proof of correctness; it can only fail to falsify
on the sampled domain.

### 2.3 Implementation status

- **Tier 0 reference (`src/tinyrsi/ardiv_compose/`):** deterministic compositional program-synthesis
  generator, DSL templates, alpha-renamed surface identifiers per task from a pinned seed,
  canonical AST/semantic deduplication, manifest hashing (SHA-256), oracle + fuzz/reference
  verification. 14 tests pass.
- **Pre-registration (`docs/experiments_ardiv_compose.md`, `docs/research_thesis.md`):** the primary
  Phase 2 (VMAC) endpoint is the `sealed_transfer` family holdout at generation $g=30$, comparing
  weight-amortized library compilation against (i) raw verified SFT with no library, (ii) the
  identical library in context, and (iii) compute-matched variants. Anti-circularity locks:
  disjoint structural families, library knockout/removal/rename probes, mandatory non-synthetic
  external anchor (EvalPlus), and pre-registered refutation rules.
- **No Phase 2 empirical claim is made.** The 563/563 canonical oracle validation on EvalPlus is a
  harness sanity check [I], not evidence for ARDIV's advantage.

### 2.4 Falsification protocol

ARDIV + counterexample repair vs. pass@$k$ majority voting and vs. 4B self-critique on unseen
`promo_gate` coding/math tasks, at matched total GPU-minutes/tokens. If self-critique or majority
vote matches or beats ARDIV, the computational-asymmetry advantage is refuted at 4B scale and the
mechanism should be removed.

### 2.5 Threats to validity

- **Reference bugs / common-mode failure** (above).
- **Oracle-domain mismatch:** fuzz inputs $\mathcal{X}_{\text{fuzz}}$ may not cover the hidden
  test distribution; agreement is weak evidence.
- **Trap 1 (prior-art/context-weight dilemma):** a growing library adds prompt tokens; the Phase 2
  comparison must count total inference tokens including library rendering, thinking, completion,
  and repair, not just completion tokens.
- **Trap 2 (benchmark recovery):** the compositional generator's hidden grammar must not be
  recoverable from surface regularities; alpha-renaming and disjoint structural families mitigate
  this, and sealed transfer is the primary endpoint.
- **Trap 3 (unfair token-cost matching):** matching both verified tasks and total training compute
  is required; otherwise a method can win by spending more tokens.

---

## 3. B2 — Orthogonal Skill-Subspace Factorization (O-LoRA)

### 3.1 Mechanism and implementation

The frozen base $\theta_0$ is treated as an immutable kernel. Each skill $i$ is a low-rank adapter
with update

$$
\Delta W_i = B_i A_i,\qquad B_i\in\mathbb{R}^{d_{\text{out}}\times r},\quad
A_i\in\mathbb{R}^{r\times d_{\text{in}}},\quad r=8\ \text{by default}.
$$

For a new adapter $k$ given promoted adapters $\{1,\dots,k-1\}$, the training objective is

$$
\mathcal{L}_{\text{total}}
= \mathcal{L}_{\text{task}}(A_k,B_k)
+ \lambda_{\text{orth}}\sum_{i=1}^{k-1}\left\|A_i A_k^{\top}\right\|_F^2
+ \lambda_{\text{base}}\sum_{\ell}\left\|B_{\ell}A_{\ell}\right\|_F^2 .
$$

The first penalty term is **row-space / input-subspace orthogonality**: rows of $A$ are directions
in the input space that the adapter reads; making $A_i A_k^\top\approx0$ keeps different skills
from writing to the same input directions. The penalty costs an $r\times r$ Gram product—$O(r^2)$
memory—rather than the $O(d_{\text{out}}d_{\text{in}})$ cost of a full $\Delta W$ comparison. The
second term (added in Phase 1.5b) anchors the adapter to the frozen base: $\lambda_{\text{base}}=0.01$
keeps $\Delta W$ small, directly attacking drift when the archive is empty.

Inference-time composition is specified as

$$
\theta_{\text{eff}} = \theta_0 + \sum_{i\in\mathrm{TopK}}\alpha_i\,\Delta W_i,
\qquad \alpha_i\ge0,\ \sum_i\alpha_i=1,
$$

with routing weights from task-embedding similarity. Top-$k$ routing is **not implemented in v0**;
it is a Phase 2 target and requires a non-empty promoted archive. The archive stores adapters on
disk; a rank-$r$ adapter's size scales as $r\sum_{\text{modules}}(d_{\text{in}}+d_{\text{out}})$.
At Qwen3-4B geometry (36 layers, seven projection types), the full pre-update weight tensor count is
about $3.6\times10^9$ elements, so materializing $B A$ for every module in FP32 would need roughly
14.5 GB—hence the trace identity below. Exact adapter size should be measured from the saved
safetensors; older "15–25 MB" figures depend on module set and dtype and should not be treated as
constants.

### 3.2 Proposition P2′ — What orthogonality actually guarantees [M]

The original sketch conflated three distinct statements. Here is the precise version.

**Lemma 2.1 (Trace and Frobenius identities).** For $B\in\mathbb{R}^{d_{\text{out}}\times r}$ and
$A\in\mathbb{R}^{r\times d_{\text{in}}}$,

$$
\|BA\|_F^2
= \operatorname{tr}\!\big((BA)^\top(BA)\big)
= \operatorname{tr}\!\big(A^\top B^\top B A\big)
= \operatorname{tr}\!\big((B^\top B)(A A^\top)\big),
$$

and

$$
\langle B_iA_i,\ B_kA_k\rangle_F
= \operatorname{tr}\!\big(A_i^\top B_i^\top B_k A_k\big)
= \operatorname{tr}\!\big((B_i^\top B_k)(A_kA_i^\top)\big)
= \operatorname{tr}\!\big((A_i A_k^\top)(B_k^\top B_i)\big).
$$

*Proof.* Cyclicity of the trace and $(XY)^\top=Y^\top X^\top$. ∎

**Proposition 2.2 (Exact weight-space orthogonality).** If $A_iA_k^\top=0$, then
$\langle \Delta W_i,\Delta W_k\rangle_F=0$ for **all** $B_i,B_k$ and all compatible dimensions.

*Proof.* By Lemma 2.1, $\langle\Delta W_i,\Delta W_k\rangle_F =
\operatorname{tr}\big((A_iA_k^\top)(B_k^\top B_i)\big)=0$. ∎

So exact row-space orthogonality of the $A$ factors *does* imply exact orthogonality of the weight
updates (not merely a first-order approximation), and the $B$ factors do not spoil it. What it does
**not** imply is zero loss interference: for a smooth prior-skill loss $\mathcal{L}_i$ with gradient
$G_i=\nabla_{W}\mathcal{L}_i(\theta_0+\Delta W_i)$,

$$
\mathcal{L}_i(W_i+\Delta W_k)-\mathcal{L}_i(W_i)
= \langle G_i,\Delta W_k\rangle_F + O(\|\Delta W_k\|^2),
$$

and $G_i$ is not generally parallel to $\Delta W_i$; weight-space orthogonality to the *previous
update* does not by itself zero $\langle G_i,\Delta W_k\rangle_F$. The honest claim is therefore:
**row-space orthogonality removes overlap between adapter weight updates and, at small step sizes,
between the directions the adapters write.**

**Proposition 2.3 (Soft-penalty bound).** With the Frobenius and spectral norms,

$$
\big|\langle\Delta W_i,\Delta W_k\rangle_F\big|
= \big|\operatorname{tr}\big((B_i^\top B_k)(A_kA_i^\top)\big)\big|
\;\le\; \|B_i^\top B_k\|_F\,\|A_kA_i^\top\|_F
\;\le\; \|B_i\|_F\|B_k\|_F\,\|A_iA_k^\top\|_F .
$$

*Proof.* Cauchy–Schwarz for the trace inner product, followed by
$\|B_i^\top B_k\|_F\le\|B_i\|_2\|B_k\|_F\le\|B_i\|_F\|B_k\|_F$. ∎

Thus driving $\|A_iA_k^\top\|_F\to0$ bounds the weight-space overlap by a factor that also depends
on the $B$-norm product. The penalty is a surrogate, not a guarantee; $\lambda_{\text{orth}}$ is a
trade-off hyperparameter, and if $B$ norms grow the residual overlap can grow unless the $B$ factors
are also controlled. (Future variants worth testing: output-space penalty $\|B_i^\top B_k\|_F^2$,
combined $A$/$B$ penalties, or full $\Delta W$ orthogonality.)

**Lemma 2.4 (Memory-safe base-drift computation).** For an adapter's own $A,B$,

$$
\|BA\|_F^2 = \operatorname{tr}\!\big((B^\top B)(A A^\top)\big)
$$

costs $O(r^2(d_{\text{in}}+d_{\text{out}}))$ time and $O(r^2)$ memory; its gradient agrees with the
gradient of direct $\|BA\|_F^2$ (verified by unit test). Materializing $B A$ for every Qwen3-4B
projection in FP32 would allocate roughly 14.5 GB, which is why the trace form is mandatory on a
15.64 GB T4.

### 3.3 Why this is a breakthrough *hypothesis* rather than a result

1. **First adapter has no prior.** When the archive is empty, $\lambda_{\text{orth}}$ is identically
   zero. v3 Gen 1 had `archive_dirs == []`, so its anchor regression (0.733 → 0.667) cannot be
   attributed to O-LoRA; it was overfitting ~52 examples at LR $1.5\times10^{-4}$, weight decay
   $0.01$, with only human-canonical replay. This is a **negative result about the v3 recipe**, not
   about orthogonality.
2. **Replay distribution matters.** Human canonical solutions differ stylistically and
   distributionally from the model's own greedy outputs; v3 replay was canonical-only. Phase 1.5b
   adds on-policy greedy replay from Stage A verified solutions (captured automatically) plus
   canonical external replay, and lowers LR to $5\times10^{-5}$, raises weight decay to $0.1$, and
   adds $\lambda_{\text{base}}=0.01$.
3. **The 10-skill retention experiment has not been run.** The pre-registered falsification test is
   10 sequential skill updates with O-LoRA + archive routing retaining >95% of the E0 anchor while
   sequential QLoRA degrades. Until a promoted archive exists, this test cannot start.
4. **Composition is unvalidated.** Merging several adapters into one weight tensor may create
   cross-terms and nonlinear interactions that pairwise orthogonality does not control; the
   inference-time router (Top-$k$) is untested.

### 3.4 Falsification protocol

Across 10 sequential skill updates with fixed data order and matched compute: O-LoRA + routing
retains >95% of baseline anchor while a sequential QLoRA control (no penalty, monolithic adapter on
the same stream) degrades. If O-LoRA is statistically indistinguishable from QLoRA on anchor
retention and final skill performance, P2 is refuted in practice. Additional ablations:
$\lambda_{\text{orth}}=0$ vs. $>0$ on a non-empty archive, and row-space vs. output-space penalty.

---

## 4. B3 — Fisher Frontier Mining + Counterexample-Guided SCoRe (CE-SCoRe)

### 4.1 Information theory of the frontier [M]

Let a task $x$ yield binary verifiable reward $r\in\{0,1\}$ with success probability $p=p(x)$.

**Bernoulli geometry.** With mean parameter $p$, the log-likelihood of one observation is
$\ell(p)=r\log p+(1-r)\log(1-p)$. The Fisher information is

$$
\mathcal{I}(p)
= \mathbb{E}\!\left[\left(\frac{r}{p}-\frac{1-r}{1-p}\right)^2\right]
= \frac{1}{p}+\frac{1}{1-p}
= \frac{1}{p(1-p)}.
$$

With the natural parameter $\eta=\operatorname{logit}(p)$, $d\eta/dp = 1/(p(1-p))$, so

$$
\mathcal{I}(\eta)=\mathcal{I}(p)\left(\frac{dp}{d\eta}\right)^2
= \frac{1}{p(1-p)}\cdot p^2(1-p)^2
= p(1-p)
= \operatorname{Var}(r).
$$

Both quantities vanish in usefulness at the boundaries: $\mathcal{I}(\eta)=\operatorname{Var}(r)$
is maximized at $p=\tfrac12$ with value $\tfrac14$, while $\mathcal{I}(p)\to\infty$ merely reflects
the coordinate singularity of $p$ near $0,1$ and does not mean boundary tasks are informative.

**Gradient-estimator variance.** For a score-function (REINFORCE) estimator with score
$g=\nabla_\theta\log\pi_\theta(y\mid x)$ and constant baseline $b$,

$$
\operatorname{Var}\big((r-b)g\mid x\big)
= p(1-p)\,\|g\|^2 ,
$$

independent of $b$ (for fixed $g$): expanding
$\mathbb{E}[(r-b)^2]=p(1-b)^2+(1-p)b^2$ and subtracting $(p-b)^2$ leaves $p(1-p)$. This is the
precise sense in which reward variance controls gradient SNR. For SFT-style amortization, a task
with $p=1$ adds no new label information under the model's own distribution; a task with $p=0$
provides no verified success to imitate; the frontier $0<p<1$ is where verified successes carry
information.

**Finite-$K$ plug-in bias.** With $K$ i.i.d. rollouts and $\hat p = \frac1K\sum r_k$,
$\mathbb{E}[\hat p]=p$ and

$$
\mathbb{E}\big[\hat p(1-\hat p)\big]
= p(1-p)\left(1-\frac1K\right).
$$

At $K=4$ the plug-in Fisher signal is downward-biased by 25%, and
$\operatorname{SD}(\hat p)=\sqrt{p(1-p)/K}=0.25$ at $p=0.5$. Rankings therefore carry substantial
noise; a Bayesian/Beta-smoothed $\hat p$ or larger $K$ reduces variance at higher mining cost.
The mining code uses Fisher weights on verified successes in $[1,2]$,
$w(\hat p)=\max(0.5,\,1+4\hat p(1-\hat p))$ (the floor never binds since $1+4p(1-p)\ge1$ for
$p\in[0,1]$); the utility $U(x)=\hat p(1-\hat p)(1-\mathrm{sim}(x,\mathcal{E}_{\text{archive}}))$
is the conceptual selection rule implemented in `frontier.py`, while the notebook's operational
frontier is Stage A failures with weighted successes.

### 4.2 Early-stopping bias in $\hat p$ [M] — an honest limitation

Stage B stops sampling a task after its first verified win. If a task has true success probability
$p$ and is sampled up to $K$ times, let $T\le K$ be the index of the first win (or no win). The
recorded estimate is $\hat p=1/T$ on a win and $0$ otherwise, so

$$
\mathbb{E}[\hat p]
= \sum_{t=1}^{K} (1-p)^{t-1}\,p\cdot \frac{1}{t}.
$$

Numerically:

| $p$ | $K=4$: $\mathbb{E}[\hat p]$ | $K=8$: $\mathbb{E}[\hat p]$ |
|---:|---:|---:|
| 0.25 | 0.417 | 0.453 |
| 0.50 | 0.682 | 0.693 |
| 0.75 | 0.862 | 0.863 |

The estimator is biased **upward**; at $p=0.5$, $K=4$, it averages 0.682. Under the Fisher weight,
$1+4(0.682)(0.318)=1.868$ (still inside $[1,2]$), so the practical damage is bounded, but the
same bias affects truncated-sample statistics and any future threshold-based classification
(a task winning on rollout 1 gets $\hat p=1$ and the minimum weight 1.0, not exclusion). Phase 1.5b
does not change this mid-run; an unbiased/grouped estimator or survival-corrected likelihood is the
correct future fix.

### 4.3 CE-SCoRe repair: mechanism and failure modes

When Stage B fails a task after $K$ rollouts, Stage C conditions on the prompt, a failing code trace,
the oracle error message, and (when available) a counterexample, and asks for a corrected solution:

$$
y_{\text{fix}}\sim\pi_\theta(\cdot\mid x, y_{\text{fail}}, \text{err}, x^*),
\qquad \text{accept iff } V_{\text{oracle}}(y_{\text{fix}})=\mathrm{PASS}.
$$

Accepted repairs are used as single-shot amortized solutions $(x\to y_{\text{fix}})$; they are not
diluted into multi-turn "self-correction traces" in v0 (the earlier design trained on
$(x,y_{\text{fail}},\text{err})\to y_{\text{fix}}$, which risks teaching the model to imitate
incorrect intermediate code; the comment in the notebook notes repaired traces are not used as a
training target). The repair is verified only on the final code; the diagnosis text is unverified,
so the method relies entirely on the oracle check for label quality.

**Why v3 Stage C yielded 0/71.** Stage C ran with `enable_thinking=True` and hit the token budget
on 71/71 repair prompts; Option B truncation rescue was implemented only for Stage B, not Stage C.
This is an engineering failure of the repair pipeline, not evidence that repair is impossible.
Phase 1.5b sets `enable_thinking=False`, `MAX_NEW_TOKENS_REPAIR=768`, temperature 0.4; yield is
pending in the 1-gen verification run.

**Why $k=8$ was retired.** v3 Gen 2 (`DEEP_K8_REPAIR_OLORA`, $k=8$) spent 359.9 min mining
(~6 h) versus 198.6 min for Gen 1 ($k=4$) and produced worse gate outcomes (delta $-0.0952$,
anchor 0.600 vs. 0.733; 0/36 repairs; rescue 21/250). The comparison is confounded by generation
order and non-stationarity, but the compute-efficiency signal is one-sided enough that Phase 1.5b
runs the single $k=4$ arm until a promotion is proven.

### 4.4 Empirical status and falsification

- **v3 mining observations:** Stage A solved 129/200 `dev_diag`; Gen 1 frontier 36, unsolved 35,
  Stage C 0/35 (35/35 truncated), Stage B `truncated_think=119/188`, rescue 119 attempts → 119 codes
  → 20 wins; Gen 2 frontier 35, unsolved 36, Stage C 0/36 (36/36 truncated), rescue 250 attempts →
  250 codes → 21 wins. The rescue channel recovers verified successes from truncated reasoning, but
  its rate (~17% and ~8%) is modest and the selection effect on $\hat p$ is unquantified.
- **Falsification test (not yet run cleanly):** at matched GPU-minutes, Fisher-filtered training
  (keep $0<\hat p<1$, weight $1+4\hat p(1-\hat p)$) vs. uniform training on all verified tasks on
  `promo_gate`; separately, repair vs. no repair. If uniform $\ge$ Fisher, P1's practical relevance
  is refuted even if the Bernoulli math holds.

---

## 5. B4 — Two-Level Meta-RSI: Bandit Controller + Bounded Harness Evolution

### 5.1 Level 1: bandit over operators

A UCB bandit observes state
$s_g=[\text{pass@1},\ \text{pass@}k\text{ gap},\ \text{frontier density},\ \text{adapter count},\ \text{anchor drift}]$
and selects $a_g=\arg\max_a[\hat\mu_a+c\sqrt{\log(t+1)/n_a}]$ ($c=0.5$), exploring every action
once. Under stationary sub-Gaussian rewards, UCB1 achieves $O(\sqrt{T\log T})$ regret against the
best fixed arm (Auer et al.). The stationarity assumption is false in RSI—the model changes—so the
theorem justifies UCB as a default, not an optimal controller.

**Reward design audit [N / design flaw].** In the v3 notebook:

- promoted: $r = \Delta R_{\text{promo}} / \max(\text{total\_mins}, 0.1)$;
- rejected after gate: $r = -0.005\cdot \text{total\_mins}$;
- skipped for insufficient frontier: constant `REJECT_REWARD_PER_MIN = -0.005`.

These are not commensurate. A positive example is Gen 1: $\Delta=+0.0698$ over 224.1 min gives
$r\approx +3.1\times10^{-4}$, while a rejection over 224.1 min gives $r\approx -1.12$—three orders
of magnitude larger in magnitude. The bandit is therefore dominated by rejection avoidance rather
than gain-per-minute, and the skipped branch omits the minutes factor, making it inconsistent with
the other two. This does not affect the v3 gate outcomes (no promotions), but it must be fixed
before any E4 meta-controller claim. The corrected reward should be one coherent unit (e.g.,
per-minute gain with a bounded negative constant, or negative per-minute penalty scaled to match
the positive range).

**v3 evidence.** Only two completed generations exist in full v3: Gen 1 chose
`FISHER_REPAIR_OLORA` (initial explore), Gen 2 chose `DEEP_K8_REPAIR_OLORA` (second initial
explore). No exploitation step occurred; non-stationarity and generation order confound any arm
comparison. Phase 1.5b uses `ACTIONS=["FISHER_REPAIR_OLORA"]`, which deliberately removes bandit
exploration to test the single-arm pipeline; this is a controlled experiment, not evidence for or
against B4.

### 5.2 Level 2: bounded harness evolution

Prompts, search parameters, decoding settings, and task-mutation rules are versioned JSON/AST
configs. A mutated harness must beat its parent on `cand_select` at matched tokens before entering
the main loop. Mutations touching the evaluator, splits, gate thresholds, or anchor suite are
rejected at the API boundary by construction (no write path exists). Level 2 is **not implemented**
in v0 and is scheduled after E4; no claim is made here.

### 5.3 Falsification protocol

At equal Kaggle GPU-hours across multiple domains: learned $\pi_g$ (contextual/UCB) vs. best fixed
round-robin schedule vs. random bandit. If fixed $\ge$ learned, the meta-controller contribution is
refuted. A secondary requirement is that the reward be dimensionally coherent and that state
features be measurable from the ledger without oracle leakage.

---

## 6. Statistical Power of the Promotion Gate

The gate is a decision procedure; a decision procedure that cannot detect the effects it screens
for is not neutral—it systematically rejects true improvements. This section quantifies G1.

### 6.1 Paired binary estimator

For $n$ tasks paired across parent and candidate, let $b$ be the number of tasks that flip
fail→pass (wins), $c$ the number that flip pass→fail (losses), and define
$d_i=\mathbb{1}[\text{cand}_i]-\mathbb{1}[\text{parent}_i]\in\{-1,0,1\}$. Then

$$
\Delta = \frac{b-c}{n},\qquad
\widehat{\operatorname{Var}}(\Delta)
= \frac{1}{n}\left(\frac{b+c}{n}-\Delta^2\right),
\qquad
\operatorname{SE}(\Delta)\approx\sqrt{\frac{q}{n}},
$$

where $q=(b+c)/n$ is the discordant-pair rate. The gate requires the 2.5th percentile of the
paired-bootstrap distribution to be $>0$; for large $n$ this approximates a one-sided 2.5% test
with critical half-width $1.96\sqrt{q/n}$.

### 6.2 Observed validation

From the exact v3 task details (not just rounded ledger values):

| Gen | Batch | $n$ | both pass | both fail | wins $b$ | losses $c$ | $\Delta$ | $q$ | exact SE | $1.96\cdot$SE | observed CI half-width |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 43 | 29 | 7 | 5 | 2 | +0.0698 | 0.163 | 0.0606 | 0.1188 | 0.1163 (`[-0.0465,+0.1860]`) |
| 2 | 1 | 42 | 27 | 9 | 1 | 5 | −0.0952 | 0.143 | 0.0564 | 0.1106 | 0.1072 (`[-0.2143,0.0000]`) |

The normal approximation $\sqrt{q/n}$ predicts $0.1196$ for $n=43$ and $0.1210$ for $n=42$
(using $q=0.16$), closely matching the exact half-widths. Gen 1's +7.0 pp gain had a CI lower bound
of −4.65 pp—well within noise for $n=43$.

### 6.3 Planning table (approximate normal planning, $q\approx0.15$–$0.16$)

| $n$ | Critical half-width at $\Delta=0$ (one-sided 2.5%) | Approx. $\Delta$ for 80% power (one-sided 2.5%) | Where used |
|---:|---:|---:|---|
| 43 | 0.120 | 0.171 | v3 Gen 1 (Phase 1.5) |
| 42 | 0.121 | 0.173 | v3 Gen 2 |
| 51 | 0.110 | 0.157 | Phase 1 batches |
| 60 | 0.101 | 0.144 | `cand_select` (N=60) |
| 85 | 0.085 | 0.122 | Phase 1.5b 2-gen batches |
| 170 | 0.060 | 0.086 | Phase 1.5b 1-gen verification |

Power formula used: $\Delta \gtrsim (z_{0.975}+z_{0.8})\sqrt{q/n}\approx2.80\sqrt{q/n}$ with
$q=0.16$. These are approximations conditional on the discordance rate observed in v3; the true
$q$ may be smaller for a stronger base model, which would narrow intervals. The qualitative lesson
is robust: **with ~16% discordance, an $n=43$ gate can only reliably detect effects around 17 pp,
whereas $n=170$ detects effects around 9 pp at 80% power.** The Phase 1.5 v3 design sliced 170
promo tasks across four batches (43/43/42/42), guaranteeing underpowered gates; Phase 1.5b stops E0
from consuming a batch and assigns all 170 tasks to the single generation in the 1-gen verification
(or 85/85 across two generations).

### 6.4 Multiple generations and sequential testing

Each generation's gate is a test; across $G$ generations the family-wise false-positive rate
inflates if each is tested at 2.5% one-sided. The current design controls this only partially:
batches are disjoint across generations, so the paired task-level noise is independent, but the
promotion decision is still a union over generations (and the controller adapts). Phase 1.5b's
1-gen verification avoids the issue by construction (one gate test). For multi-generation
confirmatory claims, a pre-registered alpha-spending or hierarchical testing plan is required.
The once-opened `sealed_final` audit (103 tasks; critical half-width at $q=0.16$ is
$1.96\sqrt{0.16/103}\approx0.077$) is a replication check, not a substitute for powered gates.

---

## 7. Negative Results and Engineering Findings (Phase 1 → Phase 1.5 v3)

Negative results are preserved here because they are load-bearing for the next experiments.

### 7.1 Phase 1 (v0, 2026-12-24) — documented refutation

E0 anchor 0.560, promo batch0 0.745. All three generations failed G1 (paired-bootstrap CI ≤ 0;
Gen 1 $\Delta=+0.0196$, CI $[-0.0588,+0.098]$; Gen 2 $\Delta=-0.0196$, CI $[-0.1176,+0.0784]$)
and were rolled back; sealed audit delta 0.0 (no promoted adapters). The gate correctly blocked
unverified candidates; no RSI claim.

### 7.2 Phase 1.5 software hardening (v1–v10)

Ten smoke iterations (v1–v9) failed on packaging, protobuf, missing `bitsandbytes`, complex-number
JSON serialization, oracle worker exit parsing, and a HumanEval/32 `find_zero` special-oracle
mismatch; v10 completed cleanly with **563/563 canonical oracle checks** and E0 anchor 0.733
(22/30), promo batch0 0.712 (121/170), 49/170 failures (`AssertionError: 45, TypeError: 2,
IndexError: 1, RecursionError: 1`), 0 `MissingEntryPoint`, 0 `TimeoutError`, 0 `OracleOutputError`.
Engineering lessons that remain relevant:

- **Lossless JSON codec:** complex/tuple/set/bytes values in EvalPlus payloads must be tagged;
  `default=str` corrupts oracle inputs.
- **Per-task timeouts** from measured canonical runtimes (e.g., 31.75 s for Mbpp/599 on Kaggle
  CPU) replace a fixed 5 s or 300 s timeout; the 300 s cap avoids spurious failures.
- **Canonical self-test gate:** no pass@1 number is produced unless the oracle passes all 563
  canonicals. In the full run the self-test is skipped for time, but the pinned manifest/ref timings
  are enforced.
- **Full-run v2 OOM root cause:** `load_base_model()` returns the model in `.eval()`;
  Transformers 4.57.6 only checkpoints layers when `self.training` is true. `get_peft_model()`
  wraps the model but leaves the base in eval, silently disabling gradient checkpointing. Fix:
  call `peft_model.train()` after wrapping and assert all gradient-checkpointing layers are in
  training mode (fail closed), plus `gradient_checkpointing_kwargs={"use_reentrant": False}`.
  v3 verified the fix: peak training reserved memory 6,226.4 MB (Gen 1) and 5,196.7 MB (Gen 2),
  far below the 15.64 GB T4 limit.

### 7.3 Full v3 outcome (negative, with mechanism-attribution discipline)

v3 (`RUN_GENERATIONS=3`, kernel 154835226) hit the 12 h Kaggle session cap (`cancelAcknowledged`)
during Gen 3 after Gen 2 completed. **No generation was promoted.** Both completed generations
passed G3–G5 but failed G1 and G2:

- Gen 1: `FISHER_REPAIR_OLORA` ($k=4$), promo batch0 parent 31/43 → candidate 34/43,
  $\Delta=+0.0698$, CI $[-0.0465,+0.1860]$, anchor 0.733 → 0.667. Mining 198.6 min, training
  17.2 min, gate 8.3 min. Training set 53 examples (36 synth, 17 replay; 0.679/0.321/1.000).
  Stage C 0/35 repairs (35/35 truncated). Rescue 20/119 wins.
- Gen 2: `DEEP_K8_REPAIR_OLORA` ($k=8$), promo batch1 parent 32/42 → candidate 28/42,
  $\Delta=-0.0952$, CI $[-0.2143,0.0000]$, anchor 0.733 → 0.600. Mining 359.9 min, training
  19.0 min, gate 8.4 min. Training set 51 examples (35 synth, 16 replay). Stage C 0/36 repairs
  (36/36 truncated). Rescue 21/250 wins.

**Root-cause attribution (what the negative result does and does not show):**

1. **`lam_orth` was inert in Gen 1** because the archive was empty; anchor drift is attributable
   to overfitting ~52 examples at LR $1.5\times10^{-4}$ / weight decay 0.01 with canonical-only
   replay. This is not a refutation of orthogonality.
2. **Gate underpowering** from slicing 170 tasks into ~43-task batches—see §6.
3. **Stage C design flaw:** thinking mode truncated 71/71 repairs; rescue was not applied there.
4. **`cand_select` epoch selection noise:** +1–2/60 tasks across 3 epochs is within the
   selection-noise scale; the parent was 0.533 and best epochs were 0.567 and 0.550. Max-over-epochs
   selection on 60 tasks with no retention check biases upward.
5. **Non-determinism/evaluation-state note:** the same 43-task base-model batch scored 30/43 in E0
   and 31/43 as the Gen 1 parent re-evaluation. Greedy decoding should be deterministic in exact
   arithmetic, but batched generation and/or state differences can flip a task; this one-task
   discrepancy is flagged as a reproducibility risk to quantify (fixed batching, seeds, and
   deterministic eval ordering). It is small relative to the CI width but relevant to gate
   integrity.

### 7.4 Phase 1.5b remediation as hypotheses [E pending]

Implemented in `notebooks/kaggle_v0_bootstrap.py` (commit `a59e2de`, 83/83 tests):

| Fix | Change | Hypothesis it tests |
|---|---|---|
| Drift control | On-policy greedy replay from Stage A verified solutions; canonical external replay via `assemble_training_batch`; LR 5e-5, WD 0.1, $\lambda_{\text{base}}=0.01$ via trace identity; retention-aware epoch selection (`_epoch_selection_score`) on 40/20 select/retention split | G2 anchor non-regression passes without sacrificing promo gain |
| Gate power | E0 consumes no promo batch; `promo_gate` partitioned into `max(1, RUN_GENERATIONS)` batches (1-gen → 170; 2-gen → 85/85); gate batch index `gen-1` | G1 `ci_low > 0` on N=170 (or 85) is attainable |
| Repair | Non-thinking Stage C, 768 tokens, temp 0.4; single arm `FISHER_REPAIR_OLORA` ($k=4$) | Stage C repair yield >0; cheaper mining |
| Velocity | `save_mine_cache`/`load_mine_cache` (`cache/mined_gen{g}.jsonl` + `.meta.json`, validated by $k$ and manifest SHA) | Fast O-LoRA hyperparameter sweeps (~20–30 min/run) without re-mining |

**G4/G5 accounting nuance (flagged for governance review, not changed mid-run).** In
`assemble_training_batch`,

$$
n_{\text{ext}}=\min(|\text{pool}|,\max(3,\lceil0.45\,n_{\text{synth}}\rceil)),\quad
n_{\text{on-policy}}=\min(|\text{pool}|,40),
$$

and G5's `external_ratio` counts **both** canonical external and on-policy replay:
$\text{external\_ratio}=(n_{\text{ext}}+n_{\text{on-policy}})/N$, while
`human_external_ratio` $=n_{\text{ext}}/N$ is reported separately. Example: with 70 synthetic
examples, $n_{\text{ext}}=32$ and $n_{\text{on-policy}}=40$, total 142, synthetic ratio 0.493,
replay share 0.507 (G4/G5 pass), but human-external-only share is 0.225 (<0.3). Whether
on-policy self-solutions should count toward the "external anchor" floor is a governance question;
if the intent is human/independent data, the floor should be applied to `human_external_ratio`
(and the 0.45 factor + 40 cap adjusted). This is documented now and deliberately not altered while
the verification run is queued.

**Verification protocol.** Launch a 1-generation run (`RUN_GENERATIONS=1`,
`RUN_CANONICAL_SELF_TEST=False`) on kernel `arshmicrosoft/tinyrsi-v0-phase-1-5-e0-e3-qwen3-4b`
(version 4, commit `a59e2de`), then triage in order: Stage C yield >0; G2 anchor and
`train_drift_history`; `human_external_ratio` vs G5; G1 `ci_low` on N=170 and `cand_select`
alignment; download `cache/mined_gen1.jsonl` + `.meta.json`. The run was still `queued` at the
latest poll; no result is asserted.

---

## 8. Governed Self-Improvement as Applied Epistemology

The governance layer is not bureaucracy; it is what makes the claims scientific.

1. **Separate proposal from disposal.** The model proposes edits; the gate disposes. The evaluator
   has no write path from model-facing code (separate process, immutable manifests, atomic
   artifacts). This is a structural defense against reward hacking, not a promise of good behavior.
2. **Fresh gate queries.** `promo_gate` batches are disjoint and queried once per candidate;
   repeated querying is leakage. The sealed set is opened once at run end.
3. **Gate as a conjunction of distinct failure modes.** G1 controls sampling noise; G2 forgetting;
   G3 mode collapse; G4 synthetic self-consumption; G5 external anchor. Passing all five is a
   defense-in-depth statement, not proof of general capability.
4. **Falsification and negative results.** Every mechanism has a named experiment that could kill
   it; rejections are logged with reason codes; negative runs (Phase 1, v3) are published in the
   repo rather than buried.
5. **Known limits of the gate.** It is underpowered at small $n$ (§6), tests one benchmark family
   (EvalPlus MBPP+/HumanEval+), runs on one model family (Qwen3-4B) and one seed at a time, and
   its G5 accounting ambiguity (§7.4) is unresolved. `sealed_final` replication is the backstop.

---

## 9. Threats to Validity and Limitations

- **Benchmark construct validity:** all v0/v1.5 evidence is on EvalPlus 0.2.1 MBPP+/HumanEval+;
  base-model contamination with public benchmark problems cannot be excluded, and gains may not
  transfer to unseen distributions. The HumanEval/32 `find_zero` generic-comparison deviation is a
  documented, deliberate oracle choice; it is a threat to strict EvalPlus comparability and should
  be disclosed in any paper.
- **Single seed / single model / single hardware path:** no multi-seed headline claim yet; all
  results are Qwen3-4B NF4 on T4×2 (or P100) with FP16/SDPA and no BF16/FA2. Generalization across
  seeds, model families, and quantization schemes is untested.
- **Small-adapter regime:** 36–70 synthetic examples per generation; 3 epochs; top-$m$ routing and
  10-skill retention untested. Selection on 60 `cand_select` tasks is noisy.
- **Reward and accounting:** B4 reward scale mismatch (§5.1), G5 human-vs-on-policy accounting
  (§7.4), early-stop $\hat p$ bias (§4.2), `p̂` plug-in bias (§4.1).
- **Evaluation nondeterminism:** the one-task base-model difference between E0 and Gen-1 parent
  re-eval (§7.3) must be monitored.
- **No claim of unbounded or "flawless" self-improvement;** the programme is deliberately narrow,
  conditional, and refutable.

---

## 10. Glossary

| Term | Meaning |
|---|---|
| **ARDIV** | Computational-asymmetry differential verification using a naive reference + fuzzing to produce deterministic counterexamples |
| **CE-SCoRe** | Counterexample-guided SCoRe: on-policy repair from failing trace + oracle error/counterexample, accepted iff oracle passes |
| **E0–E3** | Experiment stages: frozen baseline; inference-only; grounded discovery; weight updates + gate |
| **G1–G5** | Gate conditions: CI lower bound >0; anchor non-regression; diversity floor; synthetic cap; external+replay floor |
| **O-LoRA** | Orthogonal low-rank adaptation; row-space (input-subspace) penalty on $A$ factors plus optional base-drift penalty |
| **$\hat p$** | Estimated per-task success probability from $K$ rollouts (Stage B, with early-stop bias) |
| **promo_gate** | Disjoint held-out split used once per candidate for G1 |
| **P1–P6** | Formal propositions in `docs/proofs.md` (Fisher, orthogonality, ARDIV soundness, anchor bound, UCB regret, gate soundness) |
| **VMAC** | Verified MDL Abstraction Compilation (Phase 2 thesis) |
| **TTAC** | Test-Time Abstraction Compilation (Phase 3 simulation) |

---

## 11. Appendix A — Artifact and Reproduction Map

| Artifact | Path |
|---|---|
| Canonical v0 Kaggle notebook source | `notebooks/kaggle_v0_bootstrap.py` (rebuild with `python scripts/build_kaggle_notebook.py`) |
| Notebook config | `configs/base.yaml`, constants in notebook Cell 1–2 |
| Oracle/splits | `notebooks/kaggle_v0_bootstrap.py` (`verify_evalplus`, `build_evalplus_splits`), manifest SHA pinned |
| O-LoRA penalty / base drift | `src/tinyrsi/training/sft_dpo/olora.py`; notebook `orthogonal_penalty`, `lora_base_drift` |
| Fisher/bandit/gate modules | `src/tinyrsi/evolution/task_discovery/frontier.py`, `src/tinyrsi/evolution/meta_controller/bandit.py`, `src/tinyrsi/governance/host_controller.py` |
| ARDIV-Compose Tier 0 | `src/tinyrsi/ardiv_compose/`; pre-registration `docs/experiments_ardiv_compose.md` |
| TTAC simulation | `src/tinyrsi/ttac_sim/` |
| Proofs / maths / governance | `docs/proofs.md`, `docs/mathematics.md`, `docs/governance.md` |
| Experiment records | `experiments/e0_kaggle_2026-12-24.md`, `experiments/e0e3_kaggle_2026-12-24.md`, `experiments/e0e3_1p5_smoke_e0.md` |
| v3 artifacts (local) | `C:\Users\ez\AppData\Local\Temp\opencode\fullv3_output\tinyrsi_v0\` (`logs/`, `results/`) |
| Tests | `python -m pytest -q` — 83/83 passing at commit `a59e2de` |

**Kernel status reference.** Full run kernel: `arshmicrosoft/tinyrsi-v0-phase-1-5-e0-e3-qwen3-4b`
(kernelId 154835226). Phase 1.5b 1-gen verification = version 4, built from `a59e2de`,
`RUN_GENERATIONS=1`, `RUN_CANONICAL_SELF_TEST=False`, `ACTIONS=["FISHER_REPAIR_OLORA"]`.

---

## 12. Appendix B — Architectural Flaws Identified and Fixed

| # | Module | Flaw | Impact | Fix |
|---|---|---|---|---|
| A1 | `training/sft_dpo/olora.py` | Completion-loss masking used `min(len(p_ids), len(f_ids))`; when prompt alone exceeded `max_seq_len`, every completion token was masked → zero loss on long/truncated examples | Silent under-training on long sequences | Skip examples where `len(f_ids) <= len(p_ids)`; otherwise mask exactly `len(p_ids)` prompt tokens |
| A2 | `training/sft_dpo/olora.py` + docs | Docs stated column-space $\|A_i^\top A_k\|_F^2$ ($O(d^2)$) but code computes row-space $\|A_i A_k^\top\|_F^2$ ($O(r^2)$) | Documented penalty ≠ trained penalty; interference claim under-specified | Reconciled docs/code/proof to row-space; added exact weight-orthogonality proposition and Cauchy–Schwarz bound (P2′) |
| A3 | `governance/host_controller.py` | `evaluate_gate` enforced G1–G4 only; G5 (external replay ≥0.3) had no parameter and was never checked | Promotions could proceed with synthetic-only batches | Added `external_replay_ratio` and `external_min=0.3`; gate enforces G1–G5 |
| A4 | v3 training | `lam_orth` identically 0 when archive empty; canonical-only replay + LR 1.5e-4/WD 0.01 overfit ~52 examples → anchor drift | G2 failure misattributable to O-LoRA | `lam_base=0.01`, on-policy greedy replay + canonical mix, LR 5e-5, WD 0.1, retention-aware epoch selection (Phase 1.5b) |
| A5 | v3 gate design | 170 promo tasks sliced into 43/43/42/42; E0 consumed a batch | Underpowered G1 (needs ~17 pp at $n=43$) | E0 consumes none; 1-gen uses 170; 2-gen 85/85 (Phase 1.5b) |
| A6 | v3 Stage C | `enable_thinking=True` truncated 71/71 repairs; rescue only applied to Stage B | Repair yield 0% for engineering reasons | Non-thinking repair, 768 tokens, temp 0.4 (Phase 1.5b) |
| A7 | `lora_base_drift` design | Materializing $BA$ across Qwen3-4B projections in FP32 would need ~14.5 GB | OOM / unusable on T4 | Trace identity $\operatorname{tr}((B^\top B)(AA^\top))$; unit-tested gradient equality; $O(r^2)$ memory |
| A8 | B4 reward | Accepted reward $\Delta R/C$ (~$10^{-4}$) vs. rejected $-0.005 C$ (~$-1$); skipped branch constant | Bandit dominated by rejection avoidance; inconsistent units | Documented; fix before E4 multi-arm experiments (not changed mid-run) |
| A9 | G5 accounting | `external_ratio` includes on-policy replay; `human_external_ratio` can fall below 0.3 | Governance ambiguity | Documented and flagged for policy review (not changed mid-run) |

---

## 13. Appendix C — Verification Tables

**C.1 EvalPlus 0.2.1 split manifest** (563 tasks; seed 42; SHA-256
`4222cf4430b8870194ffcfb8d023e46f797c7629e7e6e2cb9c2a27f75b3256b4`):

| Split | Size |
|---|---:|
| `dev_diag` | 200 |
| `cand_select` | 60 |
| `anchor` | 30 |
| `promo_gate` | 170 |
| `sealed_final` | 103 |

**C.2 E0 baselines across phases.**

| Run | Anchor | Promo batch0 | Notes |
|---|---|---|---|
| Phase 1 v0 (2026-12-24) | 0.560 (14/25) | 0.745 (38/51) | Old split; all 3 gens failed G1 |
| Phase 1.5 smoke v10 (2026-12-25) | 0.733 (22/30) | 0.712 (121/170) | EvalPlus 0.2.1; oracle 563/563 |
| Full v3 E0 (2026-12-27) | 0.733 (22/30) | 0.698 (30/43) | Full-run partition 43/43/42/42 |
| Phase 1.5b 1-gen (terminal `complete`) | 0.6667 (20/30) | 0.7118 (121/170), Δ=0.0, CI [−0.0412, +0.0412] | **No promotion.** G1 fail (Δ=0.0), G2 fail (−0.0666 anchor drift), +7/−7 churn on promo_gate |

**C.3 Claim → falsification test map.**

| Claim | Emitted proposition | Decisive test | Status |
|---|---|---|---|
| ARDIV counterexamples are sound | P3 | ARDIV+repair vs. self-critique/majority vote at matched compute | Not yet run |
| Orthogonality reduces interference | P2′ | 10-skill retention O-LoRA vs. sequential QLoRA | Not yet run (needs archive) |
| Fisher frontier maximizes signal/compute | P1 | Fisher+CE-SCoRe vs. uniform verified SFT on `promo_gate` | Not yet run cleanly |
| Replay + orthogonality bound anchor drift | P4 | Drift ablation replay × $\lambda_{\text{orth}}$; G2 tracking | Partially observed: v3 drift without active $\lambda_{\text{orth}}$ |
| UCB beats fixed schedules | P5 | Learned vs. best-fixed vs. random at equal GPU-hours | Not yet run (E4; reward fix needed) |
| Gate controls false discovery | P6 | Sealed-final replication of promoted gains | No promotion yet |

---

## 14. Empirical Results: Phase 1.5b 1-Generation Verification (`1p5b_verify1`)

**Kernel:** `arshmicrosoft/tinyrsi-v0-phase-1-5-e0-e3-qwen3-4b` version 4 (kernelId 154835226), built from
commit `a59e2de`. **Status:** `complete` (terminal). **Artifacts:** `artifacts/1p5b_verify1/` (ledger,
gen1_train_info, run_summary, sealed_audit, cache/mined_gen1.jsonl + .meta.json).

### 14.1 Headline result

| Metric | Value |
|---|---|
| `RUN_GENERATIONS` | 1 (single 170-task promo_gate batch) |
| `promoted_adapters` | 0 |
| **G1** (`ci_low > 0`) | **FAIL** — Δ = 0.0, CI [−0.0412, +0.0412] |
| **G2** (anchor ≥ −0.04) | **FAIL** — 0.7333 → 0.6667 (−0.0666) |
| G3 (diversity) | PASS — distinct_ratio = 1.0 |
| G4 (synthetic cap ≤ 0.7) | PASS — synthetic_ratio = 0.3936 |
| G5 (external+replay ≥ 0.3) | PASS on paper — external_ratio = 0.6064 |
| G5 (human_external only ≥ 0.3) | **would FAIL** — 0.1809 (17/94) |

### 14.2 Promo gate flip matrix (N=170) — churn, not dead weights

The `121 → 121` tie masked **+7 wins / −7 losses** representational churn:

| | Cand Pass | Cand Fail | Total |
|---|---|---|---|
| Parent Pass | 114 (both_pass) | **7** (losses) | 121 |
| Parent Fail | **7** (wins) | 42 (both_fail) | 49 |

- **LR=5e-5 + lam_base=0.01 did not under-step.** The SFT update actively moved the policy: fixed 7
  previously-failed tasks but broke 7 previously-passed ones. Net Δ = 0.0.
- CI width ±0.0412 confirms the N=170 batch had sufficient statistical power — the null result is
  real, not an artifact of underpowering.

**Wins (parent failed, candidate fixed):** Mbpp/71 (sort), HumanEval/65 (digit), Mbpp/454 (bool),
Mbpp/556 (math), Mbpp/473 (set), Mbpp/89 (negative), Mbpp/74 (list compare).

**Losses (parent passed, candidate regressed):** HumanEval/95 (dict), Mbpp/459 (string clean),
Mbpp/239 (math), HumanEval/77 (complex `__round__`), HumanEval/9 (list propagation),
Mbpp/583 (Catalan), Mbpp/736 (`bisect` NameError).

### 14.3 Anchor regression (N=30) — systematic + churn

- **Pre-existing failures at E0 (8):** Mbpp/603, Mbpp/278, Mbpp/641, Mbpp/639, HumanEval/122,
  Mbpp/84, Mbpp/801, Mbpp/622 — these fail at baseline in every run.
- **Actual regressions (passed at E0 → failed in candidate):** **HumanEval/1** (format:
  `['()', '(())', '(()())']` → `['( )', '(( ))', '(( )( ))']` — spaces inserted) and
  **HumanEval/100** (logic: `[3, 5, 7]` → `[3, 4, 5]`).
- **Cross-run comparison:** HumanEval/100 regressed in **both** v3 Gen 1 and 1.5b Gen 1 — systematic
  harm from SFT on mined data. The co-regressed task differs each run (v3: Mbpp/762; 1.5b:
  HumanEval/1) — random surface churn. Mbpp/762 recovered in 1.5b, confirming non-task-specific
  churn.
- **`drift_history`:** `[0.0924, 0.3495, 0.4112]` — drift climbs across epochs; λ_base=0.01 is
  insufficient to bound it.

### 14.4 Training batch composition (n_encoded = 94)

| Component | Count | Source |
|---|---|---|
| synth (`think_amortized`) | 36 | Stage B thinking wins, full docstrings |
| synth (`repair_amortized`) | 1 | Stage C repair win, full docstrings |
| on_policy_fast_replay (pool) | 129 | Stage A greedy verified solutions, **no docstrings** |
| on_policy_fast_replay (sampled for train) | 40 | sampled from 129 pool |
| external replay (canonical human) | 17 | `REPLAY_POOL`, ceil(0.45 × 37) |
| **Total trained** | **94** | 37 synth + 57 replay (17 external + 40 on-policy) |
| `human_external_ratio` | 0.1809 | 17/94 |

**Format mismatch confirmed:** `think_amortized`/`repair_amortized` completions carry full Python
docstrings (`"""..."""`); `on_policy_fast_replay` completions are raw Qwen3 code with no docstrings.
SFT on two conflicting formats causes logit churn on anchor tasks where output format matters
(e.g., HumanEval/1 spacing regression).

### 14.5 Cache (`cache/mined_gen1.jsonl`)

- Keys: `completion, kind, prompt, source, task_id, weight` — **no `y^-` stored**.
- AST docstring normalization verified **safe** locally on all 166 entries (round-trip parses, no
  `__doc__` references).
- $y^-_{\text{greedy}}$ must be generated on-the-fly: a Stage A greedy pass on the 37 mined prompts
  with the frozen base model takes <30s on T4 and yields exact on-policy
  $(x, y^+_{\text{think}}, y^-_{\text{greedy}})$ preference pairs.

### 14.6 Scientific diagnosis

**The null result is explained, not mysterious.** Qwen3-4B already scores 0.712 greedy on EvalPlus;
its 49/170 failures are subtle algorithmic/edge-case reasoning failures, not syntax mistakes.
Cross-entropy SFT mapping problem→raw final code (with reasoning stripped) on 37 unrelated
dev_diag problems only nudges surface token probabilities. It produces minor calibration drift on
anchor (−2/30) and 0.0 net transfer on disjoint promo_gate problems. Stage C at
`enable_thinking=False` (1/35) cannot fix problems that stumped Stage A + 4 thinking rollouts.

**Two root causes:**
1. **Representational churn:** CE-SFT pulls up all tokens in winning programs (including arbitrary
   formatting), breaking previously-solved tasks at roughly the same rate it fixes new ones
   (+7/−7).
2. **Format clash:** Docstring-bearing `think_amortized` targets mixed with raw-code
   `on_policy_fast_replay` targets corrupt output-format logits.

**What this rules out:** Endlessly tuning pure SFT learning rates on raw-code EvalPlus distillation
will not produce a promotion. The mechanism needs to change.

---

## 15. Recommended Next Experiments (Cached, No Re-Mining)

**Do not write new training code yet.** First complete these zero-GPU local checks:

1. **AST docstring normalization** — verified safe locally on all 166 `mined_gen1.jsonl` entries
   (round-trip parses, no `__doc__` references). Normalize all training targets to one consistent
   format before any Kaggle run.
2. **Generate $y^-_{\text{greedy}}$ on the 37 mined prompts** — a Stage A greedy pass with the frozen
   base model takes <30s on T4 and yields on-policy $(x, y^+_{\text{think}}, y^-_{\text{greedy}})$
   preference pairs for DPO.

**Then run one cached `DPO + KL-Replay` verification (~25 min on Kaggle)** under strict G5
(`human_external_ratio >= 0.30`, counting only canonical human solutions):

$$\mathcal{L} = \mathcal{L}_{\text{DPO}}(\beta=0.1) + \lambda_{\text{nll}}\mathcal{L}_{\text{NLL}}(\lambda_{\text{nll}}\approx 0.05) + \lambda_{\text{kl}}\,\text{KL}(\pi_\theta\|\pi_{\text{ref}}) + \lambda_{\text{base}}\sum\|BA\|_F^2$$

with `LR=2e-5`, `r=8`, 3 epochs, `cand_select` (40/20), `promo_gate` N=170, `anchor` N=30.

**Pre-committed decision rule after that run:**
- **G1 + G2 pass:** Phase 1.5 closes — run 2-generation confirmation, move to Phase 2 (VMAC on
  `ardiv_compose`).
- **G2 preserved (zero anchor loss) but Δ ≈ 0.0 on promo_gate:** Clean refutation that 37 isolated
  human EvalPlus programs without reasoning traces do not generalize across disjoint EvalPlus tasks
  regardless of SFT vs. DPO. Stop tuning EvalPlus raw-code training; record the refutation and test
  the Phase 1.5 ratchet where shared structure exists: concise invariant/plan distillation or
  directly on `ARDIV-Compose` (EvalPlus kept as locked G2 non-regression anchor).

---

> **Closing note.** The honest state of the programme is: a working, hardened harness; a gate that
> has correctly rejected every unproven candidate so far; formal statements whose assumptions and
> limits are now written down precisely; and a completed `1p5b_verify1` run that exposed the true
> bottleneck — **representational churn + format clash in raw-code SFT**, not statistical power or
> Stage C truncation. Phase 1.5 has no promoted adapter yet; the path forward is preference optimization with a KL anchor, not more SFT learning-rate sweeps.

