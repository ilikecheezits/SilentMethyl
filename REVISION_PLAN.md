# SilentMethyl — revision plan (BIB-26-2670)

Decision: major revision, *Briefings in Bioinformatics*, three reviewers.
Submitted version: `main.tex` at commit `6a69757`, identical to the `main.tex`
in `paper.zip`. Due four weeks from the decision letter.

This file tracks every reviewer point: what it asks, what it costs, what has
been done, and what still needs the cluster. Item IDs (`R1.M1`, `R2.4`, …) are
used in commit messages, script docstrings and the response letter so a point
can be traced from the letter to the code that answers it.

**Companion files — this plan is not the whole record.**

| file | what it holds |
|---|---|
| `RESPONSE_TO_REVIEWERS.md` | the drafted reply to all 28 comments, each tagged `[READY]`, `[AWAITING RUN]`, `[BLOCKED — DATA]` or `[DECISION]`. This is the submission deliverable; the plan is the working record behind it. |
| `main.tex`, `supplementary.tex` | the manuscript edits themselves, in red (`\new{}`). To review the prose rather than the tracker, read `git diff 6a69757 -- main.tex supplementary.tex`. |
| `figures/workflow_standalone.tex.note` | why Figure 1 cannot be fixed in this repository, with the measured label sizes. |
| `scripts/95`–`99` | the analyses. Each docstring states what the script does, what it deliberately does not claim, and which covariates or inputs were unavailable. |

**Status key**

| mark | meaning |
|---|---|
| `[x]` | done — number in hand, manuscript updated |
| `[~]` | partly done — something real computed, the rest needs the cluster |
| `[ ]` | implemented and queued, needs a GPU |
| `[!]` | needs a decision from the authors before anyone writes code |

---

## 1. The short version

Of the 27 distinct reviewer requests, **11 are already answered** from tables
that were in `extras.tar.gz` — no cluster, no retraining. **9 more are coded
and queued** as Slurm jobs that need a GPU. **4 are text or framing changes**
that are done. **3 need your decision** before any work starts.

**Corrected claim (read this first).** An earlier draft of this plan, and of
the abstract, stated that the gate decomposition "survives reordering" on the
basis of moving BOTH gates before the sequence representation. That is a
related but *different* test from the one reviewer 1 specifies, which is
sequence gate, then sequence, then context gate. The both-gates-first variant
is now reported as what it is, and the claim of order-independence has been
withdrawn from the abstract pending the full six-order run. What we can say
today: moving both gates first shifts the combined gate share from 18.7% to
19.3% in GENOA and from 19.5% to 18.9% in eGTEx -- note the shift goes in
*opposite directions* in the two cohorts, which is itself a reason not to
generalise from one exchange.

**Reconciliation of the published statistics is complete, and it surfaced a
real problem in the submitted manuscript.** See §2.

The heaviest single request is reviewer 3 major 1: a head-to-head against
DeepMethylation. See §5 — it is the one item where we recommend pushing back
rather than complying in full.

---

## 2. Reconciliation of published statistics (instruction item 1)

Every published statistic we re-derived now reproduces **exactly**, and the
process found a reporting problem that the reviewers only half-spotted.

| statistic | published | reproduced | verdict |
|---|---|---|---|
| GENOA combined-gate variance share | 0.18691054 | 0.186911 | exact |
| GENOA partial rank correlation | 0.01524364 | 0.015244 | exact |
| eGTEx combined-gate variance share | 0.19501158 | 0.195012 | exact |
| eGTEx partial rank correlation | 0.00906177 | 0.009062 | exact |
| GENOA marginal discrimination AUROC | 0.600197 | 0.600197 | exact |
| GENOA distance-only AUROC | 0.595280 | 0.595280 | exact |
| GENOA distance-matched AUROC | 0.555868 | 0.556967 | agrees to 0.001 |

Two causes of the earlier 0.0145-against-0.0152 gap, both mine and both fixed:

1. **The estimator.** `54_gate_decomposition.py` ranks all three vectors,
   regresses on the control ranks, then takes the *Pearson* correlation of the
   residuals. Script 97 was re-ranking the residuals and applying Spearman a
   second time. That is a different estimator. Script 97 now matches the
   published one exactly, and its docstring says why it must not be changed.
2. **The block key.** The gate analysis keys bootstrap blocks on the
   **variant** coordinate; `21_variant_evaluation.py` keys them on the
   **CpG** coordinate. The manuscript implied one convention. Both are now
   supported via `--block-key`, and we verified they give identical point
   estimates and intervals agreeing to five decimals, so the choice is
   documented rather than consequential.

The distance-matched value differs by 0.001 because script 96 re-implements
the greedy matching rather than importing it, so tie-breaking differs. The
**published estimate is retained in the manuscript**; the reproduction is
reported alongside as a check, not as a replacement.

### The reporting problem this surfaced

Chasing a 0.600-against-0.622 discrepancy showed the published discrimination
AUROCs rank by **|ΔM̂|**, the M scale, which the submitted manuscript never
states. This is the same omission reviewer 1 raised about the 0.505 figure,
but it extends to the headline numbers:

| analysis | M scale (published) | β scale | conclusion changes? |
|---|---|---|---|
| GENOA marginal AUROC | 0.600 | 0.622 | no, β is higher |
| GENOA distance-matched AUROC | 0.556 | 0.586 | no, β is higher |
| lead-mQTL magnitude correlation | **0.247** (CI 0.020–0.442) | **0.190** (CI −0.035–0.388) | **yes** |

The first two are reassuring: the manuscript quoted the *more conservative*
scale. The third is not. The magnitude correlation the manuscript reports as
nominally significant is not distinguishable from zero on the β scale, and β
is the scale the candidate ranking actually uses. Both are now reported in
the Results with the scale named, and the dependence is stated outright. This
was not something any reviewer asked for directly, and it would have been a
fair criticism at the next round.

## 3. DeepMethylation: inventory and pilot (instruction items 3 and 4)

**The earlier recommendation to resist R3.1 on cost grounds was wrong, and is
withdrawn.** The architecture is small: the reimplementation in
`scripts/99_deepmethylation_baseline.py` has **270,465 parameters** and trains
at ~1,970 examples/s on this laptop's CPU, which projects to **~0.5 h for 10
epochs** over the 345,359 training loci — and far less on a V100. Compute is
not the obstacle.

Pilot status, all verified locally:

* `selftest` passes all five geometry checks. The 414-base input is built
  correctly: 207 bases per flank, the central CpG dinucleotide removed, both
  flanks matching the source at the expected offsets.
* `train` and `score` run end to end on **real 5,000-bp sequences and real
  18-dimensional context features** from the exported candidate cohort, with a
  stand-in target, confirming the data path against the genuine column
  contract. On a uniform random target it learns nothing (β MAE ≈ 0.25), which
  is the correct null behaviour.

**The blocker is data, and it is specific.** A faithful pilot needs our
train/validation loci with targets, and those are not in the export:

| asset | status | retrieval |
|---|---|---|
| `train.csv`, `val.csv`, `test.csv` | **absent** | rebuilt by `build_data.sh` from the three below |
| TCGA-BRCA HM450 matrix | absent | public, GDC/Xena |
| `HM450.hg38.manifest.tsv.gz` | absent (only the CpG-island variant is exported) | public, Zhou *et al.* |
| `hg38.fa` | absent | public, UCSC |
| per-locus targets for the 26,570 **test** CpGs | **present** | `results/.../predictions.csv` (`true_beta`) |
| 18-dim context features and masks | present for the candidate cohort | export |
| 5,000-bp sequence strings | present for the candidate cohort only | export |

So: targets and coordinates exist for the *test* split, but nothing exists for
the 345,359 *training* loci. No amount of cleverness gets around that — the
model has to be trained on something. All three missing inputs are public and
none require controlled access, so this is a rebuild, not a dead end. On the
cluster `build_data.sh` already does it.

**Revised recommendation for R3.1:** run the adapted baseline. It is cheap,
the code is written and validated, and declining a comparison we could have
made is a weaker position than reporting one with its confounds stated. The
honest caveat, which is in the table caption and the script docstring, is that
substituting our annotation features for the original ones confounds
architecture with features, and that an untuned baseline can understate a
method — so a loss against SilentMethyl would be weak evidence, while a win
against it would be meaningful. The qualitative table (Table S4) is written
either way and covers INTERACT and Methven, for which retraining genuinely is
out of scope.

---

## 4. What was already possible without the cluster

`extras.tar.gz` turned out to contain the full per-seed pair-score tables for
both external cohorts, both models, seeds 42–44:

```
results/journal/ablation_breast_epithelium/{genoa,egtex}_variant_scoring/
    heldout/{fusion,sequence}/seed{42,43,44}/pair_scores.csv
```

Each row carries the predicted effect on both scales, the measured effect,
the p-value, the variant–CpG distance, the allele frequency and the
`alters_target_cpg` / `creates_cpg` / `destroys_cpg` flags. Almost every
reviewer question about concordance, stratification, matching and
CpG-altering classes is a re-analysis of these tables rather than a new
forward pass. That is why so much of this revision did not need a GPU.

The `gate_decomposition/genoa/seed42/instrumented_pairs.csv` table (60 MB) is
in the working repository already, which is what made the order-sensitivity
result above possible today.

---

## 5. Point-by-point

### Reviewer 1

**`[x]` R1.M1a — name the scale behind the 0.505 AUROC and the 0.247
correlation.**
Both were on the M scale. Fixed in the text, and every concordance metric
that script 96 writes now carries its scale in the metric name, so this
cannot drift again.

**`[~]` R1.M1b — report |predicted| vs |measured| rank correlations in the
main GENOA and eGTEx analyses.**
Script `96_revision_magnitude_and_classes.py`, run locally on the extracted
tables. It reports signed and magnitude correlations side by side on both
scales, for fusion and sequence-only, seed-ensemble and per seed, with 1-Mb
block intervals. Numbers to be pasted into the text once the full run
finishes.

**`[x]` R1.M1c — is the 0.556 matched AUROC pooled or within-pair?**
Pooled. Script 96 now reports *both*: the pooled AUROC and a within-pair
concordance (fraction of matched pairs where the significant member has the
larger predicted magnitude, ties at one half, null 0.5). Stated explicitly in
Methods.

**`[ ]` R1.M2a — repeat the 440-variant ranking with seeds 43 and 44, report
top-10 recurrence, and give NCOA2's rank and signed Δβ̂ per seed.**
Queued: `jobs/single_tissue/65_candidate_seeds.sbatch`. No code change was
needed — `60_candidate_background.py` already accepts `--seeds 42 43 44` and
`61_candidate_stability.py` already computes top-k overlap, per-variant sign
consistency and a consensus ranking. The job adds a small block that writes
NCOA2's per-seed rank and signed Δβ̂ to `stability/ncoa2_per_seed.csv`.
Every reviewer asked for this and the manuscript already lists it as an open
item, so it is the highest-priority run. **Honest warning: the answer may be
unflattering.** A rank-1 variant from one seed can easily fall outside the
top ten in another, and if that happens the NCOA2 paragraph has to be rewritten
rather than reported with a caveat. Budget for that outcome.

**`[~]` R1.M2b — the benchmark excludes CpG-altering variants, but NCOA2
destroys a nearby CpG; compare against measured effects for that class.**
This is answerable from the existing tables, because the exclusion was applied
at analysis rather than at scoring: the pairs were scored and are still there.
Script 96 splits every pair into four classes — `alters_target_cpg`,
`destroys_nearby_cpg` (target intact — NCOA2's class), `creates_nearby_cpg`
and `cpg_neutral` — and reports the signed metrics inside each, with counts,
so we can say whether the class the candidate belongs to behaves like the
benchmarked class. Running now.

**`[~]` R1.M3 — gate decomposition under the reversed order, and a summary
over all six orders.**
Two parts. The two-way sequence-against-gate comparison needed only the five
vertices the published tables already hold, and is **done**: 18.7% against
19.3%, above. The full six-order table needs three more vertices of the swap
lattice, so `54_gate_decomposition.py` was extended to write all eight
(`M_V<d><gd><gc>`, three extra head evaluations on tensors already in memory,
no extra DNABERT pass), and `97_gate_order_permutation.py` computes every
order plus the order-independent Shapley attribution. Queued as
`jobs/mechanism/55_gate_order.sbatch`, which also re-runs the analysis against
the published tables as a cross-check. Script 97 reproduces the published
18.7% and the sequence-gate > context-gate ordering exactly, which is our
evidence it is wired up correctly.

**`[ ]` R1.M4 — are high cross-tissue-variance CpGs also hard for a
breast-trained model? Report the paired per-decile error difference, and
redo the deciles excluding breast.**
Needs the joint-model predictions (`results/journal/joint/`, extracted) and
the per-tissue target tables. The paired statistic the reviewer writes out,
D = |B − B̂_withoutbreast| − |B − B̂_breast| per decile, is a CPU-only
computation, but the variance deciles must be rebuilt from the four per-tissue
target columns, and those live in the bulk `data/` that is not in the export.
**This one is gated on rebuilding part of `data/`, not on a GPU.** The
reviewer is right to ask: breast *was* included in the variance, so the same
measurement enters both axes, and we should report the colon/kidney/lung-only
version as the primary.

**`[~]` R1.m1 — paired CIs for fusion vs each single-input model; per-seed or
combined; 1-Mb block assignment across a boundary.**
The block rule is answered and now stated in Methods: blocks are keyed on the
**CpG** coordinate (`cpg_chr`, `cpg_pos_hg38 // 1e6`), so a variant on the far
side of a boundary travels with its CpG. `16_paired_model_bootstrap.py`
already produces the paired intervals; they need to be added to table S1.
Script 96 averages *predictions* across seeds, not errors, and reports per-seed
rows alongside, which is the distinction the reviewer asks about.

**`[ ]` R1.m2 — did the external analyses screen variants inside the probe
hybridisation sequence?**
Honest answer: only `MASK_general` was applied, which is not the same screen.
A variant in the 50-bp probe body can disturb hybridisation and create
apparent allelic signal, and direction agreement *is* higher at short
distances, which is exactly where probe-body variants sit — so this is a real
alternative explanation for part of the signal and deserves a sensitivity
analysis, not a sentence. Needs `HM450.hg38.manifest.tsv.gz` with probe
sequences, which is not in the export. Same screen answers R3.5's
single-base-extension question. **Recommend doing this one properly.**

**`[!]` R1.m3 — Do–Tycko: how the observed allelic contrast was defined and
aligned to ALT−REF, whether both summaries cover the same CpGs, and whether
averaging Δβ̂ instead of ΔM̂ changes direction agreement.**
The alignment and CpG-set questions are answerable from
`53d_tycko_build.py` and need a careful read of that script, not new compute.
The β-scale re-average is cheap. Flagged for a decision because the reviewer
is pointing at a real hazard — averaging across CpGs whose effects oppose each
other can flip a sign — and if the β-scale average disagrees with the M-scale
one, that has to be reported rather than buried.

**`[x]` R1.m4 — how is the attention score sₜ computed, and the context
perturbation details.**
Read from `training_common.py`. sₜ = tanh(w·uₜ + b) where uₜ is the
ReLU-activated convolutional feature, not the raw DNABERT embedding, and the
pooled vector sums those same convolutional features. The manuscript's
"embedding at position t" was loose; corrected. Perturbation details to be
read off `23_context_permutation.py` and stated.

### Reviewer 2

**`[~]` R2.1 — clarify population-level vs individual prediction; sensitivity
to coverage, cell composition, batch, age, field effects.**
The population-level point is already in the Results and is now sharper in the
abstract and Methods. Coverage sensitivity exists (Fig. S1b). Cell
composition, batch and age need TCGA clinical and methylation-matrix access,
i.e. a `data/` rebuild; field effects are already cited as a limitation
(`teschendorff2016field`). Recommend answering with the existing coverage
analysis plus an honest limitation, and adding a median-vs-mean target
sensitivity if `data/` is rebuilt anyway.

**`[!]` R2.2 — add nine suggested citations.**
See §5. Eight of the nine are off-topic. This needs your decision.

**`[~]` R2.3 — describe the resampling unit; report counts of independent
variants, CpGs, genes and loci; paired CIs.**
Script 96 writes an inventory for every test: pairs, unique variants, unique
CpGs, unique genes, 1-Mb blocks and chromosomes, for the whole set, the
CpG-neutral subset, the significant subset and each CpG class. This is a
straightforward and complete answer.

**`[~]` R2.4 — full balance diagnostics and sensitivity for the matched
analysis; match on more covariates; alternative thresholds; permutation
nulls.**
Threshold sensitivity (1e-5, 1e-6, 5e-8) and the distance-only control are in
script 96 now. Standardised-mean-difference balance diagnostics and matching
on baseline methylation, MAF, substitution type, CpG-island context and gene
region are **not yet written** — this is the largest remaining piece of CPU
work and needs the CpG-island manifest (extracted) plus observed methylation
for the control CpGs. Planned as `98_matching_diagnostics.py`.

**`[x]` R2.5 — the decomposition is order-dependent and its components are
correlated, so do not read the variance shares as independent biological
contributions.**
Agreed without reservation, and the manuscript already said the breakdown
"does not measure the separate biological effects". Strengthened: the text now
states the interaction term is charged to whichever piece moves second, gives
the reordered share, and points to the Shapley attribution as the
order-independent summary.

**`[ ]` R2.6 — NCOA2 across seeds and under stricter matching; state plainly
that the STK11 probes are in training chromosomes and that a known coding
consequence does not validate a predicted methylation effect.**
Seed part is R1.M2a. The STK11 disclaimer was already present but hedged;
it is now blunt. Stricter matched background needs the seed runs first.

**`[~]` R2.7 — unified comparison with existing methods, and stratification by
tissue, distance, effect size, germline/somatic and CpG-altering class.**
Script 96 does distance, effect-size quartile and CpG class for both cohorts
and both models. Tissue is the cohort contrast (breast vs blood) and is
already caveated as confounded with ancestry and design. Germline/somatic is
not stratifiable within these cohorts — both are germline; the somatic set has
no measured effects at all, which is the honest answer and the reason the
candidate screen is framed as prioritisation. "Unified comparison with
existing methods" overlaps R3.1.

### Reviewer 3

**`[!]` R3.1 — compare against DeepMethylation, INTERACT, Methven.**
The heaviest request in the set. See §5.

**`[~]` R3.2 — precision among top-ranked variants and enrichment at
different thresholds.**
Script 96 computes precision at the top 1/2/5/10/25% against two null
rankers (distance-only and random) plus the base rate and lift. This is a
fair and direct answer to "is it actually usable for prioritisation", and it
is the analysis most likely to *help* the paper, because it is the question
the intended user has.

**`[x]` R3.3 — can a model trained on locus-to-locus variation estimate
genotype-dependent change at one locus? Discuss the cohort-median limitation.**
This is the paper's own central thesis and the reason the two tasks are
evaluated separately, so it is answered by pointing at the existing design and
sharpening the Discussion. The matched genotype+methylation data the reviewer
asks for *is* GENOA and eGTEx, which are already the external benchmarks.

**`[ ]` R3.4 — compare gated fusion against concatenation+MLP and weighted
averaging.**
A fair hit: the manuscript never tests the gating mechanism itself, only the
value of combining modalities. `training_common.py` already had a `concat`
mode; `mean` (parameter-free average) and `scalar` (one learned mixing weight)
were added, with `--fusion_mode` flags on `12_train_fusion.py` and
`13_test_model.py`. Queued as a 3-task array,
`jobs/single_tissue/66_fusion_mechanism_ablation.sbatch`. Each reuses the
published frozen towers and retrains only the fusion stage, so it is hours
rather than days. **If the three land within the gated model's seed spread
(±0.0037 β MAE), say so plainly rather than claiming gating wins.**

**`[~]` R3.5 — more extensive matching, independent lead/fine-mapped mQTLs,
probe hybridisation and single-base-extension exclusion.**
Overlaps R2.4 and R1.m2.

**`[ ]` R3.6 — candidate stability across seeds; methylation in tumours
carrying these variants; GWAS caveats.**
Seed part is R1.M2a. `data/build_tcga_tumor_cohort.py` exists, so checking
observed methylation in TCGA-BRCA tumours that carry the NCOA2 variant is
feasible in principle, but needs the methylation matrix from a `data/`
rebuild. Worth doing: it is the closest thing to real evidence available for
this candidate, and reviewers 2 and 3 both asked.

**`[x]` R3.m1 — put quantitative external results in the abstract.**
Done. The submitted abstract had dropped the external numbers in favour of
gate-decomposition prose; the signed correlations, the distance-matched AUROC
and the matched lead-mQTL AUROC are back in.

**`[x]` R3.m2 — were imputation medians computed from the training set only?**
Yes. `data/build_training_data.py` computes them under `train_mask`, with the
two PhyloP features pooled. Stated in Methods.

**`[x]` R3.m3 — rationale for the 1.483 × 10⁻⁵ threshold.**
From `data/egtex_significance_threshold.py`; stated in Methods.

**`[ ]` R3.m4 — Figure 1 labels are too small.**
Figure work, no compute. Needs a pass over the fig1 source.

**`[x]` R3.m5 — define the gate share and say whether the gates sum to one.**
They do **not**. The gates are two independent sigmoids, so each is in (0,1)
and their sum is unconstrained; the plotted share is
g_seq / (g_seq + g_ctx). This was genuinely ambiguous in the submitted text
and is now defined in Methods. Worth noticing that this makes the reviewer's
instinct correct: a "share" of two unnormalised gates needs its denominator
spelled out.

**`[x]` R3.m6 — RMSE is a primary metric but missing from table S1.**
Either add the RMSE columns or stop calling it primary. Recommend adding;
the numbers are in the existing per-seed metric JSONs.

**`[x]` R3.m7 — grammar: "comprised of", missing spaces before parentheses.**
Fixed throughout, including six missing spaces before parentheses.

---

## 6. What to run when the cluster is back

In dependency order. Nothing here needs retraining a tower.

| # | job | answers | GPU | wall |
|---|---|---|---|---|
| 1 | `jobs/single_tissue/65_candidate_seeds.sbatch` | R1.M2a, R2.6, R3.6 | 1×V100 | ~2 h |
| 2 | `jobs/mechanism/55_gate_order.sbatch` | R1.M3, R2.5, R3.4 | 1×V100 | ~8 h |
| 3 | `jobs/single_tissue/66_fusion_mechanism_ablation.sbatch` (array 0–2) | R3.4 | 1×V100 ×3 | ~6 h each |
| 4 | `build_data.sh` (REPRODUCE.md §4) — rebuild `data/` | unblocks R1.M4, R1.m2, R3.1, R3.6 | none (RM) | ~100 GB, hours |
| 5 | `jobs/single_tissue/67_deepmethylation.sbatch` | R3.1, R2.7 | 1×V100 | <1 h |

Run 1 first: it is cheap, every reviewer asked for it, and its outcome decides
how much of the NCOA2 material survives. Start 4 in parallel on a CPU
partition on day one, because four separate items are waiting on it and it is
the long pole — not the GPU work.

Before submitting anything, do the cluster port the export README lists —
partitions, `--gpus=v100-32:1`, `module load`, `SILENTMETHYL_PY`, and the
hardcoded Bridges-2 path at
`reproducibility/manuscript_checks/coverage_by_split.py:16`. The three new
job scripts follow the existing Bridges-2 conventions and need the same
edits.

Script 98 (R2.4, R3.5) and script 95 (R1.m3) are **done and run locally**; see
§2.4 and §2.5. Still to be written, all CPU but blocked on a partial `data/`
rebuild: the probe-body screen (R1.m2, part of R3.5) and the paired transfer
deciles (R1.M4). The tumour-methylation check (R3.6) is answered: see the
tracker. Note that R1.m2 is unblocked by `build_data.sh`, which already fetches
the full HM450 manifest carrying the probe-design fields.

---

## 7. Things that need your decision

**5.1 Reviewer 2's citation list.** All nine PMIDs were checked against
PubMed:

| PMID | topic | relevant |
|---|---|---|
| 39541192 | DNA methylation typing, Nanopore + attention | **yes** |
| 42531061 | RNA isoform reconstruction (PacBio) | no |
| 42566707 | long-read SNP/indel calling | no |
| 41400872 | cell-type isoform expression | no |
| 41939349 | drug–target interaction | no |
| 40903750 | drug–drug interaction | no |
| 40328048 | scRNA-seq clustering | no |
| 37826950 | genomic island detection | no |
| 35348640 | HPV mutation database | no |

Eight of nine have no bearing on methylation, variant effects or multimodal
fusion. Citing them would pad the reference list with work the paper does not
build on, which is what coercive citation looks like from the outside, and a
reader who follows them finds nothing. Recommendation: cite 39541192, where
the connection is real, and reply that the others were reviewed and judged
outside the paper's scope. That is a normal and defensible response. If you
would rather add them all to avoid friction, say so and it takes five minutes
— but it is your name on the reference list, so the call is yours.

**5.2 Reviewer 3's DeepMethylation comparison (R3.1). SUPERSEDED — see
§3 and §7d.** This section previously recommended declining a retrained
comparison on cost grounds. That was wrong: the architecture is 0.27 M
parameters and trains in well under an hour. The recommendation is now to
**run it**, once `data/` is rebuilt. INTERACT and Methven remain
qualitative-table only; §7d states the reason to give and the reason NOT to
give.

**5.3 The honest framing problem.** Reviewers 2 and 3 both circle the same
thing: the fusion model does not beat sequence-only on any external
variant-effect benchmark, and the matched AUROCs (0.556, 0.505) are close to
chance. The manuscript already says this, to its credit. The risk in revision
is responding to every individual point so thoroughly that the paper reads as
if the problem were addressed rather than acknowledged. We would rather make
the negative result *more* prominent — it is the paper's most defensible
contribution, and the separation of the two tasks is what makes it worth
publishing. Tell us if you would rather steer the other way, because it
changes how several of these responses get written.

---

## 7b. Matched-control diagnostics (R2.4, R3.5) — done

`scripts/98_matching_diagnostics.py`, run locally over the exported pair
tables; outputs in
`results/journal/ablation_breast_epithelium/matching_diagnostics/`.

**The reviewers were right that distance matching is not enough.** Before
matching, the standardised mean difference between significant and control
pairs was 0.72 for MAF in GENOA and 1.14 in eGTEx. Distance matching reduced
neither: 0.65 and 0.99 remained. Predicted baseline methylation and CpG
island membership were also imbalanced.

**The result survives anyway, which is the useful finding.** Matching
additionally on MAF, substitution class and island position removes every
|SMD| > 0.1 in GENOA and keeps 3,952 of 4,037 significant pairs (97.9%
common support, no control reused). Within-pair discrimination:

| scheme | GENOA β | GENOA M | eGTEx β |
|---|---|---|---|
| distance only | 0.597 (0.561–0.633) | 0.564 (0.525–0.600) | 0.639 (0.513–0.829) |
| + MAF | 0.613 (0.580–0.652) | 0.584 (0.549–0.622) | 0.608 (0.492–0.739) |
| + substitution | 0.604 (0.569–0.650) | 0.580 (0.544–0.618) | 0.632 (0.518–0.750) |
| + island | 0.588 (0.543–0.624) | 0.564 (0.525–0.601) | 0.611 (0.491–0.763) |

Matching MAF *raised* discrimination rather than removing it, so the
imbalance was not generating the signal. Within-pair label permutation put
the observed value above all 2,000 draws in both cohorts (the floor, p =
5e-4).

Residual imbalance in baseline methylation persists in eGTEx (0.11–0.12) and
is stated in the manuscript. Two covariates could not be built: local
sequence composition needs hg38, and neither cohort's exported statistics
carry LD or fine-mapping annotation. Script 98 accepts a
`--sequence-composition-csv` so the first becomes available after the `data/`
rebuild without editing code.

## 7c. Do–Tycko scale contrast (R1.m3) — done

`scripts/95_tycko_scale_contrast.py`; outputs in
`results/journal/asm_validation_tycko/scale_contrast/`. Reproduces every
published M-scale value exactly (direction agreement 0.590028 against
0.590027700831025; signed Spearman 0.241034 against 0.24103357748323104).

On the β scale the values are the same or marginally higher in all three
strata, so **unlike the mQTL magnitude analysis, the ASM conclusions do not
depend on the scale.** Worth saying explicitly in the response: the scale
dependence we found is specific to one analysis, not a general property.

The sign-flip question has a clean mechanical answer. β and M are strictly
monotone, so a single prediction cannot flip; the published deltas are strand
averages, and averaging in M space before differencing is not the same as
differencing in β space. Measured: 176 of 9,822 fusion pairs flip, and **all
176 are pairs whose own forward and reverse-complement views already disagree
in sign** — zero flips among the 6,503 strand-agreeing pairs. Where they flip
the effect is negligible (median |Δβ| 2.1e-4 against 4.4e-3). Ties change
results below the fourth decimal under all three conventions.

## 7d. Comparator scope — VERIFIED against the papers

All three papers were read in full from PMC (PMC9407663, PMC11924033,
PMC13340841). **Three claims I made earlier were wrong and are corrected
here.** The earlier version of this section, and the INTERACT and
DeepMethylation rows of Table S4, were derived from titles and abstracts.

### Correction 1 — INTERACT uses NO context features at all

Table S4 said INTERACT's context input is "tissue-specific chromatin". That is
false. Verbatim: *"The model takes a one-hot encoded DNA sequence of 2 kb as
input, and the DNAm level of the CpG site centered in the DNA sequence as
output."* INTERACT is **sequence-only**. Tissue specificity comes from
training on tissue-specific methylation, not from chromatin inputs. My earlier
exclusion reason — "needs brain-specific chromatin features" — was therefore
also wrong.

Its variant procedure is *in silico* mutagenesis: introduce the allele, pass
both sequences, difference the predicted levels. **That is structurally
identical to SilentMethyl's paired allelic scoring.** Code is public.

The honest exclusion reason is different and narrower: INTERACT is pretrained
on ~26 million CpG sites from 179 hippocampal WGBS samples, then fine-tuned on
EPIC arrays for 21 samples per tissue (brain, blood, saliva, buccal — no
breast). The paper shows pretraining materially helps. We have no breast WGBS
corpus of that scale, so a faithful retrain is not available to us; an
unpretrained retrain would compare against a knowingly weakened version.

### Correction 2 — DeepMethylation's published target is BINARY, not continuous

Table S4 said "continuous β", and `scripts/99` line 150 says the linear head is
continuous "per the paper". Both misrepresent it. The published primary model
predicts **methylation status as a probability** (AUROC 0.909); a regression
variant is reported as a secondary extension, and the paper states that for
variant effects *"the current DDM framework quantifies genetic effects as
changes in predicted methylation probability"*, acknowledging this *"does not
directly correspond to absolute changes in methylation levels"*.

Our adaptation uses MSE on continuous β, which is a **departure from the
published primary formulation**, not a reproduction of it. Fix the comment,
the table, and the Table S5 caption.

### Correction 3 — the nearby-CpG premise was wrong for all three

No comparator takes neighbouring measured methylation as an input.
DeepMethylation explicitly tested it: *"our model does not explicitly model
neighboring CpG sites. Although incorporating features from the nearest CpG
provided only marginal improvement."* Methven's second input is single-cell
ATAC-seq, not methylation. INTERACT has no second input. **The
data-disadvantage argument has no factual basis and must not be made.**

### Verified comparator table (supersedes Table S4 as written)

| method | sequence input | second input | target | tissue |
|---|---|---|---|---|
| SilentMethyl | 1,000 bp, CpG-centred | 7 tracks + 2 PhyloP + masks | cohort-median β, M, binary | breast epithelium |
| INTERACT | 2 kb, CpG-centred, one-hot | **none** | per-sample bulk DNAm level, EPIC | brain, blood, saliva, buccal |
| DeepMethylation | 414 bp, 207 per flank | tissue-specific epigenomic features | **binary methylation status (probability)**; regression secondary | multiple, incl. blood |
| Methven | DNABERT-2 embeddings, positional cutting up to 100 kb | **single-cell ATAC-seq** | **meQTL direction + slope** | CD4+ T cells, monocytes |

### The legitimate distinction, stated without overreach

**CORRECTED.** An earlier version of this section said Methven "requires
personalised single-cell ATAC-seq" and that it "has seen the target" while we
have not. Both were too strong.

Verbatim from the paper: the ATAC-seq data "for matching CD4+ T cell meQTL and
monocyte meQTL were downloaded from the EpiMap Repository... which includes
aggregated and uniformly re-processed functional genomics data from 3030
references". That is public reference data for a matching cell type -- the same
kind of input we use -- not per-participant measurement. The paper discusses
personalised ATAC-seq as a capability the architecture permits, not as a
requirement of the trained model. A breast-epithelium reference track would
plausibly be available, so the data obstacle is much weaker than claimed.

Nor is it test-set exposure. Methven was supervised on meQTL slopes from the
meQTL EPIC Database in CD4+ T cells: a different cohort and tissue from GENOA
and eGTEx. Being trained on the same *kind* of label is not the same as having
seen our evaluation data, and saying otherwise would be unfair to them.

What survives is a real but narrower distinction: Methven is supervised
directly on meQTL effect direction and slope, while SilentMethyl is supervised
on locus-level methylation and derives allele effects by differencing. A
head-to-head on mQTL concordance compares a model trained for that task
against one evaluated on it zero-shot. That is worth stating as a difference in
task formulation; it is NOT grounds for calling the comparison unfair, and the
letter no longer does.

### Job 67 scope — DDM is reproducible, so extend it

DeepMethylation's DDM is a plain forward-pass difference: *"we first introduced
a variant allele in a given DNA sequence of 207 bp flanking a CpG site. Each
sequence (with or without the introduced variant allele) was then passed to
the trained DeepMethylation model... estimated by the difference of the
predicted DNA methylation probability."* Nothing proprietary, no extra data.
Code at https://github.com/wrli1215/DeepMethylation.

**DONE.** `scripts/99 delta` implements it and `jobs/single_tissue/67` now runs
it on both cohorts after training. Five geometry checks pass: variants at
either base of the target CpG return None, a variant 208 bp out returns None,
one at exactly 207 bp is scored with exactly one base changed across 414, a
reference-base mismatch raises rather than silently skipping, and the central
CpG is absent from both the reference and alternate inputs.

**Coverage, measured in advance so the comparison is not discovered to be
underpowered on the cluster.** The 207-bp reach excludes most pairs, but not
most *significant* pairs:

| cohort | scoreable pairs | of which significant | share of all significant |
|---|---|---|---|
| GENOA | 27,688 of 66,495 | 3,640 | 3,640 of 4,037 = 90% |
| eGTEx | 32,157 of 76,893 | 449 | 449 of 466 = 96% |

Every comparison against SilentMethyl must be restricted to these pairs.
`ddm_summary.json` writes the counters so the restriction is auditable.

The paper also reports a sequence-only DDM_seq variant, which maps onto our
sequence-only tower and would make the comparison two-by-two; not implemented
yet.

---

## 8. State tracker

States: `planned` → `coded` → `queued` (submitted to scheduler) →
`verified` (outputs checked) → `written` (manuscript updated) → `answered`
(response letter drafted).

| item | state | output path | manuscript location |
|---|---|---|---|
| R1.M1a scale labelling | written | — | Results §3.3, §3.4; Methods §2.4 |
| R1.M1b magnitude correlations | written | `revision_reanalysis/signed_concordance_by_class.csv` | Results §3.3 ¶3 |
| R1.M1c pooled vs within-pair | written | `revision_reanalysis/discrimination_and_matching.csv` | Results §3.4 ¶2 |
| R1.M2a candidate seeds | coded, queued | `candidates_r1/stability/` | Methods §2.3 (`\pending`) |
| R1.M2b nearby-CpG class | written | `revision_reanalysis/signed_concordance_by_class.csv` | Results §3.3 ¶5 |
| R1.M3 order permutation | coded, queued; two-way verified | `gate_decomposition_r1/order_permutation/` | Results §3.5 (`\pending`) |
| R1.M4 paired transfer deciles | planned — blocked on `data/` | — | — |
| R1.m1 paired CIs, block key | written (block key); planned (table S1 CIs) | `paired_model_bootstrap/` | Methods §2.7 |
| R1.m2 probe-body screen | planned — **unblocked by `build_data.sh`**, which fetches the full HM450 manifest | — | Methods §2.4 (`\pending`) |
| R1.m3 Do–Tycko β/M contrast | **verified** | `asm_validation_tycko/scale_contrast/` | Results §3.4, Table S7 |
| R1.m4 attention score, perturbation | written (score); planned (perturbation) | — | Methods §2.2 |
| R2.1 population-level target | **partial** — target stated; age/batch/composition/field-effect sensitivity still open | — | Abstract; Methods §2.1 |
| R2.2 citations | **written** — all nine cited | — | Intro ¶2; bibliography |
| R2.3 independent units | written | `revision_reanalysis/*_summary.json` | Results §3.3 ¶1, §3.4 ¶1 |
| R2.4 balance diagnostics | **verified** (deterministic; block-level permutation; matched sets saved) | `matching_diagnostics/` | Methods §2.6, Results §3.3, Table S6 |
| R2.5 order-dependence framing | written; pending verified order run | — | Results §3.5 ¶2 |
| R2.6 STK11/NCOA2 caveats | written | — | Discussion ¶6 |
| R2.7 stratification | verified | `revision_reanalysis/stratified_signed_concordance.csv` | — |
| R3.1 comparator | coded, pilot verified; blocked on `data/`; **scope decision open, §7d** | `deepmethylation/selftest.json` | Discussion ¶7; Tables S4, S5 |
| R3.2 precision at top ranks | written | `revision_reanalysis/precision_at_top_ranks.csv` | Results §3.6 ¶5 |
| R3.3 matched genotype data | open pending inventory | — | — |
| R3.4 fusion-mechanism ablation | coded, queued | `fusion_mechanism_ablation/` | Methods §2.2 (`\pending`) |
| R3.5 extended matching | **verified** (script 98) | `matching_diagnostics/` | Methods §2.6, Results §3.3, Table S6 |
| R3.6 candidate stability, tumours | seeds queued; **tumour half answered** — 16 of 20 candidates have one carrier, so no test is available; script 94 enforces this | `candidates/tumour_carriers/` | Discussion ¶6 |
| R3.m1 abstract numbers | written | — | Abstract |
| R3.m2 train-only imputation | written | — | Methods §2.1 |
| R3.m3 threshold rationale | written | — | Methods §2.4 |
| R3.m4 figure 1 labels | **blocked — no source** | `figures/fig1_tikz_candidate.pdf` | decision needed |
| R3.m5 gate share definition | written | — | Methods §2.2 |
| R3.m6 RMSE columns | written | `sequence_baselines/`, `seed*/metrics.json` | Table S1 |
| R3.m7 grammar | written | — | throughout |

Five `\pending{}` markers remain in `main.tex` and one in `supplementary.tex`.
Every one must be resolved or removed before submission; `grep -n pending
main.tex supplementary.tex` lists them.

Both documents compile: `main.tex` at 22 pages with no undefined citations,
`supplementary.tex` clean. `makecell` is guarded with `\IfFileExists` because
it is absent from some TeX installations and was never used.

## 9. Reproducing what has been done so far

No cluster needed. On this laptop:

Every command below is run **from the repository root** and uses absolute
paths for anything outside it, so none of them depend on a `cd` having
happened first.

```bash
REPO=$HOME/SilentMethyl            # repository root
WORK=$HOME/silentmethyl-revision   # scratch for the environment and extract
mkdir -p "$WORK"

# 1. a CPU environment (this machine's system python has no numpy/pandas/scipy)
python3 -m venv "$WORK/venv"
"$WORK/venv/bin/pip" install numpy pandas scipy scikit-learn torch

# 2. the scored pair tables, from the cluster export. -C keeps the extract
#    self-contained instead of relying on the shell's working directory.
mkdir -p "$WORK/extract"
tar -xzf "$HOME/SilentMethyl_export/extras.tar.gz" -C "$WORK/extract" \
  results/journal/ablation_breast_epithelium/genoa_variant_scoring \
  results/journal/ablation_breast_epithelium/egtex_variant_scoring \
  results/journal/ablation_breast_epithelium/egtex_mqtl_positive_control \
  results/journal/ablation_breast_epithelium/egtex_mqtl_matched_negative \
  results/journal/ablation_breast_epithelium/candidates \
  results/journal/ablation_breast_epithelium/context_permutation \
  results/journal/ablation_breast_epithelium/gate_decomposition/egtex \
  results/journal/joint \
  data/datafiles_breast_epithelium \
  data/HM450.hg38.manifest.CpGIsland.tsv.gz

# 3. the re-analyses. 500 draws is the reported setting; lower values were
#    used only while developing and must not be used for reported numbers.
cd "$REPO" && "$WORK/venv/bin/python" "$REPO/scripts/96_revision_magnitude_and_classes.py" \
    --results-root "$WORK/extract" --bootstrap-draws 500 \
    --output-dir "$REPO/results/journal/ablation_breast_epithelium/revision_reanalysis"

# 4. gate-decomposition order sensitivity, both cohorts. From the published
#    five-vertex tables this yields the two-way split only; the six-order
#    table needs jobs/mechanism/55_gate_order.sbatch on a GPU.
cd "$REPO" && "$WORK/venv/bin/python" "$REPO/scripts/97_gate_order_permutation.py" \
    --instrumented \
      "genoa=$REPO/results/journal/ablation_breast_epithelium/gate_decomposition/genoa/seed42/instrumented_pairs.csv" \
      "egtex=$WORK/extract/results/journal/ablation_breast_epithelium/gate_decomposition/egtex/seed42/instrumented_pairs.csv" \
    --bootstrap-draws 1000 \
    --output-dir "$REPO/results/journal/ablation_breast_epithelium/gate_decomposition/order_permutation"

# 5. the DeepMethylation pilot: geometry checks and throughput, no data needed
cd "$REPO" && "$WORK/venv/bin/python" "$REPO/scripts/99_deepmethylation_baseline.py" selftest \
    --device cpu --output-dir "$REPO/results/journal/ablation_breast_epithelium/deepmethylation"
```

**Bootstrap settings.** All reported numbers in §2 and §5 use 500 draws for
script 96 and 200–1,000 for script 97. Where a smaller value appears in a log
it was a development run and is not a reported figure.

Script 97 reproducing the published 18.7% and the partial correlation is the
check that the re-analysis path is faithful to the original pipeline; if that
number moves, stop and find out why before trusting anything else here.
