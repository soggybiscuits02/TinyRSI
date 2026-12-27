# Research Thesis: Verified MDL Abstraction Compilation

> **Status:** Phase 2 pre-registration draft (2026-12-27). This document makes no
> empirical claim from Phase 2. Phase 1.5 is still in validation; no RSI result is
> claimed until a completed Kaggle run passes the governed gate. This thesis is
> deliberately narrowed to **one falsifiable mechanism**: verified minimum-description-
> length (MDL) abstraction compilation with weight amortization for small code models.
>
> **Pre-registration rule:** the task manifests, seeds, prompt templates, token budgets,
> gates, and analysis scripts named here must be frozen and hashed before the first
> confirmatory run. Post-hoc changes are logged as amendments and cannot be promoted to
> confirmatory evidence.

---

## 1. The Claim

**Mechanism name:** Verified MDL Abstraction Compilation (VMAC).

**Core hypothesis (H-VMAC):** At small-model scale (0.6B-4B parameters), a loop that
(1) extracts oracle-verified, MDL-selected abstractions from verified solutions during
a sleep/compile phase and (2) amortizes their composition into orthogonal low-rank
weights, produces a better total-token trade-off than both raw verified fine-tuning
and keeping the same library only in the prompt.

Formally, let $P_g$ be verified pass@1 on a held-out evaluation set after generation
$g$, and let $C_g$ be **total inference tokens** consumed to obtain that pass@1
(defined in Section 3.1). The target phenomenon is:

$$
\text{for the full loop } W \text{ versus both } R \text{ and } C:
\qquad
P_g(W) > P_g(\text{baseline})
\quad\text{and}\quad
C_g(W) < C_g(\text{baseline})
\quad\text{at matched verified training tasks and matched compute,}
$$

where $R$ is `Raw Verified SFT` and $C$ is `Library-in-Context Only`. The claim is
joint: higher accuracy alone is insufficient, and lower completion-token count alone
is insufficient. Both $P_g$ and total $C_g$ must improve under fair controls, with
positive paired-bootstrap evidence on held-out, non-circular tasks.

The mechanism is not "put library functions in the prompt and fine-tune." That
description fails the causal test because the library itself can improve output
while making input longer. The scientific question is whether **compilation into
weights resolves the small-model context-weight dilemma** in a measurable, reusable,
non-circular way.

---

## 2. Why This Is Not Just DreamCoder / LILO / TroVE + LoRA

Wake-sleep library learning, MDL-filtered abstractions, and LLM-induced verified
code libraries have strong prior art. DreamCoder established wake-sleep library
learning with MDL-style compression for symbolic program synthesis. LILO and TroVE
established that LLMs can refactor and document verified code libraries. None of
those results, by themselves, establishes the claim here.

| Work / family | What it establishes | What it does not establish for this thesis |
|---|---|---|
| **DreamCoder** (Ellis et al.) | Symbolic wake-sleep library induction; compression helps search | Not LLM weight amortization; not a total-token inference-budget comparison at 0.6B-4B; not a context-versus-weights causal ablation |
| **LILO** | LLM-assisted refactoring/documentation can induce interpretable libraries | Library remains available externally (e.g., in context/tooling); does not test moving composition into model weights or measure the prompt-token tax of a growing library |
| **TroVE** | LLM-induced toolboxes with verification for program generation | Toolbox-in-context generation, not an orthogonal-weight compilation step with matched-compute raw-SFT and context-only controls |
| **TinyRSI Phase 1.5** | Governed verification/ratchet plumbing on EvalPlus; first G1 promotion is still pending | Does not test library extraction or the context-weight dilemma; EvalPlus remains an external anchor, not the synthetic 30-generation curve |

Bibliographic details for these works must be verified before paper submission; this
document intentionally does not invent citation identifiers.

The delta claimed here is a **context-to-weight exchange rate**:

1. A verified library has two opposing effects on a small model. It shortens some
   completions by making reusable operations callable, but it adds signatures,
   docstrings, retrieval headers, and selection ambiguity to **every** prompt. At
   50+ tools, a 3-4B model can overflow its effective context or mis-select tools.
2. A weight-amortized compiler tries to move the composition pattern out of the
   prompt and into orthogonal adapter weights, optionally leaving only a compact
   retrieved or inlined interface.
3. The test is not merely "does the library help?" It is whether the full loop
   beats **both** (a) raw verified SFT with no library and (b) the identical
   library in context without weight amortization, at matched data and compute.
4. Anti-circularity controls (disjoint structural families, external human-written
   anchor, knockout/no-library/rename probes) distinguish real transfer from
   recovering a benchmark generator's hidden DSL.

If the paper reads as an incremental combination, the experiment is not doing its
job. The falsification matrix in Section 7 is the paper's spine.

---

## 3. Definitions and Notation

### 3.1 Total inference tokens $C_g$ (strict definition)

**Notation warning:** in this document and in
[`experiments_ardiv_compose.md`](experiments_ardiv_compose.md), $C_g$ means
**total inference tokens**, never completion tokens alone. Older TinyRSI planning
documents used $C_g$ for GPU-minutes; in this research programme, whole-loop compute
is written $B_g$ (equivalently $B^{\text{acq}}_g$ in the experiment protocol, for
the training/compilation pipeline) and $E_g$ (end-to-end including evaluation
inference), measured in GPU-minutes and estimated FLOPs. The older symbol should be
renamed during documentation cleanup.

For a task $x$ and a policy/artifact state at generation $g$, let:

- $T_{\text{sys+task}}$ = system, task, signature, and example prompt tokens;
- $T_{\text{lib}}$ = tokens used to render the library, including signatures,
  docstrings, definitions, retrieval headers, and any inlined helper bodies;
- $T_{\text{retrieval}}$ = tokens for retrieval/selection instructions or any model
  call used to choose library entries;
- $T_{\text{think}}$ = thinking tokens emitted by the model;
- $T_{\text{code}}$ = final code/completion tokens (including wrapper/fences if
  the harness includes them in the prompt sent to the model);
- $T_{\text{other}}$ = any other model output tokens;
- $T_{\text{repair},r}$ = prompt + output + feedback tokens for repair/retry turn $r$.

Then

$$
C_g(x) =
\underbrace{T_{\text{sys+task}} + T_{\text{lib}} + T_{\text{retrieval}}}_{C^{\text{input}}_g(x)}
\;+\;
\underbrace{T_{\text{think}} + T_{\text{code}} + T_{\text{other}}}_{C^{\text{output}}_g(x)}
\;+\;
\sum_{r \in \text{repair/retry}(x)}
\bigl(T_{\text{prompt},r} + T_{\text{think/output},r}\bigr),
$$

and for evaluation set $D$,

$$
C_g(D) = \sum_{x \in D} C_g(x).
$$

Rules:

1. **Charge every call.** If an evaluation uses $k$ samples, best-of-$k$, majority
   vote, self-consistency, or repair turns, every prompt and output from every
   attempt is charged. Never charge only the winning or final answer.
2. **Charge the library every time it is rendered.** A growing library that is
   re-sent on each prompt, each repair turn, or each retry accumulates input cost.
3. **Count all prompt text actually sent to the model.** This includes chat
   templates, system prompts, library docstrings, retrieval fragments, and oracle
   error feedback. A library in context cannot hide its tax by excluding prompt
   tokens.
4. **Use the model's pinned tokenizer** and record counts from the actual formatted
   input/output (not word or character approximations). Report input, thinking,
   completion, repair, and total tokens separately.
5. **Oracle execution is not an LLM token**, but verification wall-clock/CPU/GPU
   time is recorded and charged in total compute $B_g$/$E_g$ separately. It cannot
   be used to hide model cost.
6. **Headline $C_g$ uses a single fixed evaluation protocol.** The primary protocol
   is greedy pass@1 at a pre-registered max-new-token cap, with thinking mode fixed
   across arms. Budgeted curves use fixed per-task total ceilings, e.g.
   $B_{\text{inf}} \in \{512, 1024, 2048, 4096\}$ tokens; a task truncated before a
   valid answer counts as unsolved, and all consumed tokens count. The exact cap
   and thinking setting are frozen in the manifest for each model tier.
7. **Report both totals and efficiency:** $C_g(D)$, mean $C_g(x)$, tokens per
   verified solved task
   $C_g(D) / |\{x \in D : \hat y_g(x) \text{ passes oracle}\}|$, and a
   $(P_g, C_g)$ curve over training generations and inference budgets.
8. **Separate training/compilation tokens from inference tokens.** A separate
   training-token ledger and GPU-minute/FLOP ledger covers sleep refactoring,
   generation, verification, and optimizer steps. Headline $C_g$ is inference only;
   end-to-end $E_g$ includes all of it.

**No completion-only headline is allowed.** Completion-only accounting is the exact
failure mode that would hide the context-weight dilemma.

### 3.2 Verified performance $P_g$

For fixed evaluation set $D$ and fixed primary decoding protocol:

$$
P_g(D) = \frac{1}{|D|}\sum_{x \in D}
\mathbb{1}\!\left[\mathrm{oracle}\bigl(\text{extract}(y_g(x)), x\bigr) = \mathrm{PASS}\right].
$$

- $P_g$ is **verified** pass@1; formatting failures, timeouts, and truncations are
  failures, not silently excluded.
- The same oracle, extraction rule, prompt template, and decoding parameters are
  used across arms. Only the arm's artifact (weights, library, or both) differs.
- `sealed_transfer` is opened once after the generation loop, on pre-declared
  checkpoints; no choice is made using it. `EvalPlus` is the mandatory non-synthetic
  external anchor and is not used to shape the synthetic 30-generation curve.
- Secondary metrics include pass@$k$ for $k\in\{1,4,8\}$ (tokens charged), repair
  success rate, and external anchor regression.

### 3.3 Library $L_g$ and fixed-archive MDL ${\rm MDL}_g$

Let $L_g$ be a finite library of pure, typed, total functions with a canonical
serialization (name, signature, docstring, body, dependency order). Each function
must be:

- deterministic, side-effect-free, and free of I/O, global state, and network use;
- verified by the oracle on all declared tests/fuzz inputs;
- reused and compressive: used at least twice across verified audit/training call
  sites and part of a candidate that lowers MDL; dead or one-off helpers are
  rejected;
- free of test-specific lookup tables, hard-coded answers, and benchmark-ID
  memorization; the verifier rejects hard-coded input/output tables and constants
  that only fit particular test cases.

Let $A$ be a **fixed compression-audit archive** frozen before generation 0:
a set of dev-family tasks with canonical/verified reference solutions, disjoint from
the training task set and never part of any sealed evaluation. The same $A$ is used
for every $g$ and every arm. Define the token-MDL proxy (pinned tokenizer):

$$
{\rm MDL}_g(A; L_g) =
\frac{1}{|A|}\Bigl(h_{\text{grammar}} + \sum_{f \in L_g}
\bigl(|{\rm sig}_f| + |{\rm doc}_f| + |{\rm body}_f| + h_f\bigr)\Bigr)
+ \frac{1}{|A|}\sum_{a \in A} \operatorname{cost}(a \mid L_g),
$$

where $\operatorname{cost}(a \mid L_g)$ is the minimum token length of a verified
refactored solution for archive item $a$ that may call $L_g$, using the pinned
tokenizer and canonical formatting; if no valid shorter refactor exists, it is the
raw verified solution length. Library descriptions are paid once and amortized over
$A$, while refactored residual code is paid per item. Report total MDL as
$|A|\cdot{\rm MDL}_g$, plus byte-length and AST-node sensitivity checks. This is a
token-MDL proxy, not a claim of exact Shannon bits; if a bit-level codec is added,
it must be pre-registered as a secondary analysis.

The sleep compiler may add or replace abstractions in $L_g$ only if:

1. every affected solution still passes the oracle and differential/property tests;
2. the new library satisfies the purity/reuse/anti-hardcoding guards;
3. ${\rm MDL}_g(A; L_g) < {\rm MDL}_g(A; L_{g-1}) - \delta_{\text{MDL}}$, where
   $\delta_{\text{MDL}}$ is a pre-registered practical margin (default: 1% of the
   prior MDL, recorded in the run manifest); and
4. no evaluation split is touched for acceptance.

The fixed archive prevents moving-target compression: a library cannot appear to
improve MDL merely because generation $g$ changed the denominator or selected easier
tasks.

---

## 4. The Small-Model Context-Weight Dilemma

For a task $x$ that uses a library abstraction $f$ of description length $d_f$ and
saves $s_f$ completion tokens, the naive in-context library changes inference cost by

$$
\Delta C_{\text{in-context}}(x) \approx \underbrace{+\,d_f}_{\text{input tax paid
on every call}} \;-\; \underbrace{s_f}_{\text{completion saving}}.
$$

If the library has $m$ entries rendered on every prompt, the tax is roughly
$\sum_{f \in L} d_f$ before any task-specific savings, and it grows as the compiler
discovers more abstractions. A symbolic or external library can therefore shrink
*outputs* while making *total* inference in a small model worse, and a 3-4B model
can waste capacity selecting among dozens of tools or overflow its window.

Weight amortization changes the exchange rate. If composition is internalized in
orthogonal adapter weights $\Delta W$, inference needs less explicit description and
fewer selection tokens; the prompt can be compact or empty, while the verified
traces used to train the weights still carry the abstraction evidence. Calling this
"amortization" requires demonstrating **both** sides:

- $C^{\text{input}}_g$ does not erase the completion savings (measured including
  the library every time it is rendered);
- $C^{\text{output}}_g$ falls because reusable compositions are no longer expanded
  from scratch;
- either total $C_g$ falls at equal or better $P_g$, or tokens per solved task fall
  at equal or better verified performance;
- gains persist when the library is removed or renamed at inference (weights, not
  just memoized helper names, carry some of the gain).

The primary mechanism diagram is:

```
verified wake tasks + oracle
        |
        v
verified solutions / failure traces
        |
        v
sleep refactor -> candidate library L'
        |
        +--> oracle equivalence + fixed-archive MDL acceptance --> L_{g+1}
        |                                                         |
        |                                                         +--> compact rendering/retrieval
        |                                                         |    (tested in Library-in-Context)
        |                                                         |
        +--> refactored verified traces --> O-LoRA into weights --+--> full artifact W
        |
        +--> raw verified traces ---------> O-LoRA into weights ----> baseline R
```

The distinction between $C$ and $W$ is exactly whether the library-to-weight step is
present. The distinction between $R$ and $W$ is whether verified abstraction
compilation is present at all.

---

## 5. Experimental Predictions and Ablations

The detailed protocol, task families, counts, and budget matching live in
[`experiments_ardiv_compose.md`](experiments_ardiv_compose.md). The thesis-level
predictions are:

| ID | Prediction | Falsified if ... |
|---|---|---|
| H1 | Verified sleep compilation finds abstractions that reduce fixed-archive MDL and pass verification | MDL does not decrease, or refactored traces fail oracle/equivalence, or acceptance requires benchmark-specific hacks |
| H2 | Full loop $W$ beats `Raw Verified SFT` $R$ on sealed transfer at matched verified tasks and matched training compute | $W \le R$ on primary verified performance, or $C_g(W)$ does not improve at equal/better $P_g$ |
| H3 | Full loop $W$ beats `Library-in-Context Only` $C$ under the same conditions | $W \le C$, which refutes the necessity of weight amortization (the dilemma may remain unresolved) |
| H4 | Full loop $W$ achieves lower total $C_g$ while $P_g$ rises, with input/completion breakdown showing the context tax was actually paid | Only completion tokens fall; total tokens rise; or library-context $C$ matches $W$ |
| H5 | Gains transfer to disjoint structural families and persist under no-library/rename probes; knockout is selective | Gains are confined to seen generator idioms, disappear without prompt names, or knockout is non-selective |
| H6 | Gains align with a non-synthetic external anchor (EvalPlus) without material anchor regression | ARDIV gain grows while EvalPlus anchor degrades beyond $\epsilon=0.04$, or external estimate points opposite to the synthetic claim |

**Critical ablation:** the paper is falsified if the full `Verified MDL Sleep +
Amortized O-LoRA` arm fails to beat **both** `Raw Verified SFT` and
`Library-in-Context Only` at matched verified data and compute on the primary
endpoint. It is not enough to beat one baseline, and it is not enough to improve a
seen synthetic dev split only.

---

## 6. Anti-Circularity Contract

`ARDIV-Compose` is generated from compositional structural families. If the sleep
compiler merely recovers the generator's hidden building blocks, then rising $P_g$
and falling ${\rm MDL}_g$ can be tautological. The pre-registration closes this hole
with four locks:

1. **Disjoint structural families.** Development/training families are
   sequence/interval/window idioms. Sealed transfer families are tree-fold,
   sequence-DP, and cross-family compositions requiring structural idioms not present
   in dev training. A library extracted from dev can help only by transfer or novel
   composition, not by naming the generator's dev blocks alone.
2. **Mandatory non-synthetic anchor.** EvalPlus (human-written tests) is held out from
   the 15-30 generation synthetic curve and used as the external OOD check. Synthetic
   gains that do not align with EvalPlus are not claimed as general coding gains.
3. **Library knockout.** Deleting a compiled primitive from the inference library
   must selectively hurt tasks whose structural pattern uses that primitive, with a
   matched-control guard; non-selective or uniform effects do not establish a
   mechanism.
4. **No-library and rename probes.** Primitive removal and alpha-renaming at
   inference must retain part of the verified gain. Pure helper-name memorization is
   not weight transfer.

These are pass/fail pre-registered checks, not post-hoc explanations.

---

## 7. Refutation Criteria (Pre-registered)

The thesis is considered **supported** only if all of the following hold at the
primary pre-registered checkpoint (and replicate across at least three seeds):

1. $W$ beats $R$ on verified sealed-transfer pass@1 with paired-bootstrap 95% CI
   lower bound $> 0$ (primary comparison).
2. $W$ beats $C$ on verified sealed-transfer pass@1 with paired-bootstrap 95% CI
   lower bound $> 0$ (primary comparison), and also beats the pre-registered
   compute-matched context variant $C_{+}$ (the saved SFT compute spent on extra
   inference search, with all extra tokens charged in $C_g$).
3. $W$ improves the total-token trade-off: lower total $C_g$ at equal or better
   $P_g$, and/or lower tokens per verified solved task, **including library prompt
   tokens, thinking tokens, completion tokens, and repair turns**. Completion-only
   reductions do not count.
4. The fixed-archive MDL criterion is satisfied and verified traces remain valid;
   the library is not merely larger or more expensive.
5. Anti-circularity probes pass: sealed transfer is not the only gain; knockout is
   selective; no-library persistence retains at least 25% of $W$'s gain over $R$ with
   CI lower bound $>0$; renaming retains at least 50% of the gain (values fixed in the
   manifest; deviations require a new pre-registration).
6. The external EvalPlus anchor shows no regression beyond $\epsilon=0.04$ against
   the parent/base on the anchor suite, and the external point estimate does not
   point opposite to the synthetic claim.

The thesis is **refuted as stated** if any of the following occurs at the primary
checkpoint:

- $W$ does not beat $R$ (no benefit beyond raw verified SFT), or
- $W$ does not beat $C$ or its compute-matched variant $C_{+}$ (weights are
  unnecessary; prompt-only library suffices), or
- $W$'s total inference cost fails to improve even though an output-only metric
  looks better (the context-weight dilemma is not resolved), or
- the gain is confined to dev-family idioms / vanishes on disjoint transfer
  families / fails knockout or no-library persistence / relies on helper names
  (circularity or non-transfer), or
- EvalPlus anchor regression exceeds $\epsilon=0.04$, or external direction
  contradicts a claimed general coding improvement (the claim is at least withdrawn
  or scoped to synthetic tasks), or
- the result exists only on one seed, one dev split, or a non-pre-registered
  checkpoint.

**Mixed outcomes are reported as mixed outcomes.** For example:

- $W > R$ but $W \not> C$: weight amortization is unnecessary on this benchmark;
  report the dilemma and the failure of the compilation claim.
- $W > C$ but $W \not> R$: verified abstraction compilation adds no value over raw
  verified SFT; report refutation of H2/H-VMAC.
- $P_g$ rises with library size but total $C_g$ rises: the small-model context-weight
  dilemma is experimentally confirmed and the proposed weight-amortization claim is
  refuted unless a compact/inlined weight-only mode shows a total-token win.
- Dev performance rises while sealed transfer or EvalPlus does not: circularity /
  synthetic-overfit failure; no general claim.

No selective reporting: all seeds, negative outcomes, aborted runs, and amendments
are logged and reported.

---

## 8. Fast Science Scale Before Scarce 4B Runs

The 4B Kaggle GPU budget is the scarcest resource; 15-30 generation curves should
not be spent learning basic facts at 4B. The experimental ladder is:

| Tier | Model / substrate | Curve | Purpose | Gate to advance |
|---|---|---|---|---|
| 0 | Small synthetic DSL / CPU solver | 15-30 gens, 3 seeds | Validate generator, oracle, sleep refactor, MDL accounting, knockout/rename probes, no leakage | All oracles/tests pass; library pipeline deterministic; no sealed tasks read |
| 1 | `Qwen/Qwen3-0.6B` (4-bit NF4, FP16, SDPA where applicable) | 30-gen target; pre-declared interim at g=15; >=3 seeds | Fast science curve for $P_g$, $C_g$, MDL, transfer, ablations | H-VMAC criteria met at g=30 on pre-registered sealed transfer, or an interpretable negative result is published and no escalation |
| 2 | `Qwen/Qwen3-1.7B` | 30 gens; >=3 seeds | Scale replication and budget-matching check | Same criteria replicated; failure stops 4B escalation |
| 3 | `Qwen/Qwen3-4B` on Kaggle | 30 gens; >=3 seeds, budget-capped | Scarce confirmation and external EvalPlus anchor | Only after (a) Phase 1.5 closes with its first G1 promotion and (b) Tier 1 and Tier 2 pass the pre-registered VMAC criteria; report negative results if stopped earlier |

All tiers use the same locked protocol, family definitions, prompt templates,
token accounting, and candidate library renderer. If a tier changes a pre-registered
parameter in response to outcomes, that change is an exploratory amendment and a
fresh sealed manifest is required for any confirmatory claim.

At 4B, only the pre-registered 30-generation configuration is run; no ad-hoc sweeps.
Per-generation curves are reported at fixed token budgets and with the full
input/thinking/completion/repair breakdown. EvalPlus remains the non-synthetic
anchor, not part of the 30-generation synthetic optimization loop.

---

## 9. Relationship to TinyRSI Phase 1.5 and Deferred Ideas

- **Phase 1.5 (EvalPlus ratchet):** existing governed loop tests whether verified
  mining + O-LoRA + `cand_select`/`promo_gate` can produce a first promotion with
  G1-G5 intact. Its anchor/promo/sealed splits are not part of ARDIV-Compose's
  synthetic curve. Phase 1.5 must be reported with its actual completed run data;
  no Phase 2 claim substitutes for it.
- **Phase 2 (this thesis):** adds `ARDIV-Compose`, verified MDL abstraction
  compilation, and the three-way critical ablation. O-LoRA is the orthogonal weight
  substrate, not a separate headline claim; standard LoRA is an ablation.
- **Deferred:** fast-weight/context steering, meta-evolution controller studies, and
  30-generation EvalPlus runs are not part of this pre-registration. They remain
  separate future experiments and cannot be used to rescue a failed VMAC test.
- **Rust boundary:** no Rust rewrite now. The architecture rule is profiling first.
  If generator/oracle throughput or deterministic audit tooling becomes the measured
  bottleneck, the CPU-side boundary for future `ardiv-runner` / `abstraction-audit`
  components is the place for it; the model loop stays on GPU/Python until evidence
  justifies otherwise.

---

## 10. Threats to Validity and Open Checks

1. **Synthetic circularity:** mitigated but not eliminated by disjoint structural
   families, fixed generator seeds, alpha-renaming, knockout, and EvalPlus. If
   transfer-family gains exceed dev-family gains suspiciously or depend on generator
   quirks, investigate before claiming.
2. **Library leakage into prompts:** verified definitions are not "free"; every
   render is charged in $C^{\text{input}}$. Retrieval/selection models, if used, are
   charged too.
3. **Asymmetric compute:** raw SFT sees more tokens per example because raw
   solutions are longer; compact arms may need more epochs. Matching is both at
   equal unique verified tasks and equal total training/compile FLOPs/GPU-minutes,
   with equal-epoch and equal-token diagnostics reported transparently.
4. **Verifier strength and oracle cost:** all labels come from deterministic
   tests/fuzz/reference equivalence, never a learned self-judge; oracle CPU time is
   reported and bounded. Hard-coded answer detection and test isolation are needed.
5. **Benchmark overfitting:** no sealed-family or EvalPlus promo/sealed content in
   prompts, retraining, library induction, or hyperparameter selection. Sealed
   manifests are hashed and opened once per scale.
6. **Model scale and tokenizer effects:** conclusions are scoped to tested model
   families/sizes; token counts use each model's pinned tokenizer, so cross-model
   comparisons use tokens per solved task plus FLOPs/GPU-minutes, not raw tokens
   alone.
7. **Statistical noise:** 3 seeds minimum, paired bootstrap on identical task IDs,
   pre-declared primary comparison, and multiple-comparison discipline. Small
   $N$ external anchors are reported as guards/direction checks, not overclaimed.

---

## 11. Pre-registration Freeze Checklist

Before any confirmatory run, commit or archive and SHA-256 hash:

- [ ] This thesis and `docs/experiments_ardiv_compose.md`, including amendment log
- [ ] Generator/DSL implementation commit, reference solver, oracle tests, and task
      manifests (`compose_train`, `compose_audit`, `compose_dev`, per-scale
      `sealed_transfer`)
- [ ] Prompt templates, alpha-renaming seeds, library serialization/renderer,
      retrieval cap, tokenizer IDs, and decoding/thinking configs
- [ ] Per-tier hyperparameters, shared LR/tuning grid, batch sizes, max epochs,
      training-token budgets, and compute-matching tolerance
- [ ] Statistical analysis script (paired bootstrap 10k, all reported endpoints)
- [ ] Ledger/log schema including per-call input/thinking/completion/repair tokens,
      MDL stats, knockout/no-library/rename probes, and compute accounting
- [ ] Statement of which splits are untouched and when they will be opened

Until this checklist is complete, this is a **draft for review**, not a completed
pre-registration.
