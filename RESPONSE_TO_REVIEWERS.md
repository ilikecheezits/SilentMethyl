# Response to reviewers — BIB-26-2670

SilentMethyl: a multimodal framework for CpG methylation prediction and local
variant-effect inference

---

**STATUS: DRAFT. Do not paste into the submission system yet.**

Every response below marked `[READY]` is backed by a verified number in the
repository and can be submitted as written. Responses marked `[AWAITING RUN]`
depend on a job that needs the cluster; each states what will fill the gap and
where the number will come from. Responses marked `[DECISION]` need your call
before they can be finalised.

The manuscript edits are marked in red (`\new{}` spans in `main.tex`). Five
`\pending{}` markers in `main.tex` and one in `supplementary.tex` mark text
that cannot be written until the queued runs return.

---

## A note to both editor and reviewers

Reviewers 1 and 3 both asked whether the reported discrimination statistics
are on the β or M scale. Checking this surfaced an error of omission in the
submitted manuscript that we want to state plainly rather than bury in a
point-by-point reply: **the discrimination AUROCs were computed by ranking on
|ΔM̂|, the M scale, and the manuscript did not say so.** For two of the three
headline statistics the M scale is the conservative choice and the conclusion
is unchanged. For the third it is not:

| statistic | M scale (as published) | β scale |
|---|---|---|
| lead-mQTL magnitude correlation | 0.247 (0.020–0.442) | 0.190 (−0.035–0.388) |

The manuscript reported this as nominally significant. On the β scale — the
scale on which candidate variants are actually ranked — it is not
distinguishable from zero. Both values now appear in the Results with the
scale dependence stated explicitly, and every discrimination statistic is now
labelled by scale. We are grateful to both reviewers; this would not have
been caught otherwise.

We note for balance that the scale dependence is specific to that analysis.
The allele-specific methylation conclusions were recomputed on both scales
and are unchanged (new Table S7).

---

## Reviewer 1

### Major

**R1.M1 — Scale of reported correlations and discrimination statistics, and
magnitude as distinct from sign.** `[READY]`

Addressed in three parts.

*(a) Scale labelling.* Every discrimination and correlation statistic is now
labelled with its scale in both Methods and Results; see the note above for
the one conclusion that changes.

*(b) Magnitude as distinct from sign.* The submitted manuscript reported
signed concordance only. Magnitude correlations are substantially weaker, and
we now report them: GENOA 0.118 (M) and 0.102 (β); eGTEx 0.114
(−0.003–0.227) and 0.096 (−0.038–0.219). The eGTEx intervals include zero.
We have not softened this: the model orders the *direction* of local variant
effects better than it orders their *size*.

*(c) Pooled versus within-pair discrimination.* The published AUROC pooled
across matched pairs. Computed within matched pairs instead — the fraction of
pairs in which the significant member carries the larger predicted magnitude
— discrimination is 0.558 (0.520–0.603), so the two views agree and the
result does not depend on pooling.

**R1.M2 — Candidate robustness across seeds, and the excluded CpG-altering
class.** `[AWAITING RUN]` for (a), `[READY]` for (b).

*(a)* Multi-seed candidate stability is coded and queued
(`jobs/single_tissue/65_candidate_seeds.sbatch`, seeds 42/43/44, reporting
top-k overlap, sign consistency and a consensus ranking, plus the NCOA2 probe
per seed). The manuscript carries a `\pending` marker where this number goes.
We will not assert candidate stability before seeing it.

*(b)* The primary signed analyses exclude every variant that changes the
local CpG count, which excludes the class one of our own candidates belongs
to. We have now evaluated that class separately, and the result is favourable
rather than otherwise: nearby-CpG-destroying variants are predicted *better*
than the benchmarked class — signed ρ 0.221 in GENOA (1,441 significant
pairs, 1,146 variants) and 0.262 in eGTEx (214 pairs, 178 variants), against
0.150 and 0.238. Excluding them was conservative, and we now say so.

**R1.M3 — Gate decomposition depends on the order in which components are
replaced.** `[AWAITING RUN]`

The reviewer is correct, and we were able to confirm the concern in part
without the cluster: moving the sequence representation first and moving both
gates first give shares that differ, and they differ in *opposite directions*
in the two cohorts (GENOA 18.7% → 19.3%, eGTEx 19.5% → 18.9%). That
divergence is itself a reason not to generalise from a single order.

The full six-order decomposition, including the specific `g_d → d → g_c`
order the reviewer asked for, is coded and queued
(`jobs/mechanism/55_gate_order.sbatch`; `scripts/97_gate_order_permutation.py`
computes all six orders plus an order-independent Shapley attribution, kept
separate). We have **withdrawn** the order-independence claim from the
abstract pending that run, rather than defending it on the partial evidence.

We note that the existing instrument reproduces the published statistics
exactly (GENOA variance share 0.186911 against 0.18691054; partial
correlation 0.015244 against 0.01524364), so the six-order table will be
comparable with what was submitted.

**R1.M4 — Transfer analysis: paired errors by decile, and donor covariates.**
`[BLOCKED — DATA]`

This needs per-tissue targets that are not in our cluster export and must be
rebuilt. The rebuild is scripted (`build_data.sh`) and is queued as the first
job when compute returns. We flag it as a genuine blocker rather than claim
it is done.

### Minor

**R1.m1 — Paired confidence intervals and the block key.** `[PARTIAL]`
Methods now state that the external-cohort analyses key 1-Mb bootstrap blocks
on the CpG coordinate while the gate analysis keys on the variant coordinate.
We verified that the two keys give identical point estimates with interval
bounds agreeing to five decimals. Paired intervals for Table S1 are queued
with the ablation array.

**R1.m2 — Probe body versus single-base-extension site.** `[BLOCKED — DATA]`
Needs the HM450 manifest's probe-design fields, absent from the export.
`\pending` marker in Methods.

**R1.m3 — Do–Tycko: β versus M, sign flips, ties.** `[READY]`

Recomputed on both scales from the same scored pairs (new Table S7). The
M-scale values reproduce the published ones exactly (direction agreement
0.590028 against 0.590027700831025). On the β scale every stratum is equal or
marginally higher, so these conclusions are scale-independent.

On sign flips, we found a mechanical explanation worth stating: β and M are
strictly monotonically related, so a single prediction cannot change sign
between them. The published deltas are strand averages, and averaging in M
space before differencing is not equivalent to differencing in β space. The
scales assign opposite signs to 176 of 9,822 fusion pairs, and **all 176 are
pairs whose own forward and reverse-complement predictions already disagree
in sign**; among the 6,503 strand-agreeing pairs the scales never disagree.
Where they disagree the effect is negligible (median |Δβ̂| 2.1×10⁻⁴ against
4.4×10⁻³). Ties are scored as non-matches, the conservative convention;
excluding them or scoring them as half changes every value by less than
0.001.

**R1.m4 — Attention pooling and context perturbation.** `[READY]`
The attention score formula is now given explicitly in Methods. On the
perturbation controls, one detail contradicts what the question presumed, so
we state it directly: in the shuffled condition the missingness indicators
are permuted *together with* the values they describe, and in the median
condition the indicators are **replaced** by the majority indicator rather
than retained from the original probe. Both alleles of a pair receive the
identical perturbed context vector.

---

## Reviewer 2

**R2.1 — The target is a cohort median, not an individual's methylation.**
`[PARTIAL]`

Stated in the abstract and Methods: targets are cohort medians across 97 TCGA
solid-tissue-normal breast samples, so the model predicts population-level
methylation at a locus, not methylation in any individual. This also bounds
what the variant-effect analyses can mean, which we now say.

We acknowledge that defining the target does not by itself answer the
reviewer's question about sensitivity to donor age, batch, cell-type
composition, field effects and probe coverage. Coverage is addressed in
Supplementary Fig. S1. The remaining four require donor-level covariates
joined to the methylation matrix, which we are assembling; we will either
report the sensitivity analyses or state precisely which covariate was
unavailable and why. This item is not yet complete.

**R2.2 — Additional citations.** `[READY]`
All nine suggested references have been added. One, Dai *et al.* 2024 (PMID
39541192, nanopore methylation typing), bears directly on the quality of the
labels any methylation model is trained against and is cited in that context.
The remaining eight are cited in the Introduction as illustrations of the
breadth of deep learning in genome analysis.

**R2.3 — Independent units.** `[READY]`

Each table now states whether a row is a variant or a variant--CpG pair, and
we give the counts at every level of the GENOA analysis rather than a single
figure, because the three subsets differ substantially:

| subset | pairs | unique variants | unique CpGs |
|---|---|---|---|
| all scored pairs | 66,495 | 39,657 | 19,081 |
| CpG-neutral (primary signed analysis) | 42,866 | 26,048 | 16,687 |
| CpG-neutral and significant | 4,037 | 3,350 | 2,304 |

The matched discrimination analyses use the 4,037 significant pairs against
matched controls, so they rest on 3,350 unique variants at 2,304 CpGs; the
signed concordance analyses use all 42,866 CpG-neutral pairs. An earlier draft
of this response quoted the CpG-neutral totals against the significant
analysis, which was incorrect; the manuscript attaches them to the 42,866
pairs, as it should. Confidence intervals throughout resample 1-Mb genomic
blocks (251 in GENOA) rather than treating pairs as independent.

**R2.4 — Balance diagnostics and sensitivity of the matched comparison.**
`[READY]`

The reviewer's concern was well founded, and we report it rather than only
the reassuring half. **Distance matching alone leaves substantial imbalance**:
the standardised mean difference in minor allele frequency between
significant and control pairs is 0.72 in GENOA and 1.14 in eGTEx before
matching, and distance matching reduces neither (0.65 and 0.99 remain).
Predicted baseline methylation and CpG island membership are also imbalanced.

We therefore matched on progressively more covariates — distance, minor
allele frequency, exact substitution class, exact island position — which
removes every |SMD| above 0.1 in GENOA while retaining 3,952 of 4,037
significant pairs (97.9% common support, no control used more than once. New
Table S6).

**Discrimination is modest but is not removed by the adjustment variables
tested.** On the rematched set, within-pair discrimination is 0.585
(0.562--0.609) on the β scale and 0.566 (0.541--0.589) on M; in eGTEx, 0.608
(0.531--0.705) and 0.584 (0.518--0.680) on 416 pairs. Under the fullest
matching the intervals exclude 0.5 in both cohorts and on both scales.
Matching minor allele frequency did not reduce discrimination (GENOA β 0.601
to 0.611), though an increase under adjustment cannot by itself exclude
confounding, and we note that under distance matching alone the eGTEx M-scale
interval does include 0.5.

Two features of the data govern the resampling, and we corrected our own
handling of both.

First, most matched pairs are not independent: 66% of significant GENOA pairs
share a CpG with another pair and 28% share a variant. Significance is
therefore assessed by flipping labels once per 1-Mb block and applying the flip
to every pair in that block; flipping pairs independently gives an
anti-conservative null.

Second, because a matched control is a different CpG, 98.6% of GENOA pairs and
95.7% of eGTEx pairs span two blocks. Resampling rows by block therefore drew
one member of a pair without its partner and discarded the pair, which shrank
and biased the within-pair bootstrap. The bootstrap now resamples matched pairs
as single units keyed to the block of the significant member.

All models are evaluated on identical matched pairs, the matching is
deterministically seeded, and every matched set is retained, so each value can
be recomputed on exactly the rows it came from.

Limitations stated in the manuscript: residual baseline-methylation imbalance
persists in eGTEx (0.11–0.12); local sequence composition could not be built
because it requires per-pair reference sequence; and neither cohort's released
statistics carry linkage-disequilibrium or fine-mapping annotation. Matching
on observed covariates cannot exclude confounding by unmeasured ones.

**R2.5 — Framing of the gate decomposition.** `[PARTIAL]`
We have removed the independent- and biological-variance language. The
decomposition is now described as what it is: an attribution of predicted
variance across components of the model under a specified replacement order,
not an independent or biological variance decomposition. The order-dependence
text is held at `\pending` until the six-order run returns (see R1.M3).

**R2.6 — Candidate variants are untested hypotheses.** `[READY]`
Stated in the Discussion: neither the STK11 stop-gain nor the NCOA2
synonymous variant has been experimentally tested, and coding pathogenicity
is not evidence for a methylation effect. We also now note that the STK11
probes lie on training chromosomes.

**R2.7 — Stratified performance.** `[READY]` Stratified signed concordance is
reported by effect size, distance and CpG class.

---

## Reviewer 3

### Major

**R3.1 — Comparison against a recent method rather than only 2017 baselines.**
`[AWAITING RUN]`

We accept this. Our initial view was that a retrained modern comparator was
out of reach; that was wrong, and we checked rather than asserted it. We
implemented an adapted DeepMethylation baseline
(`scripts/99_deepmethylation_baseline.py`) preserving the published input
geometry exactly — 414 bases, 207 per flank, central CpG removed — and
verified the geometry and the full train/score path locally. The model is
270,465 parameters and reaches roughly 1,970 examples/s on a laptop CPU,
projecting to well under an hour for ten epochs. Compute was never the
obstacle.

The obstacle is data: the training split CSVs are not in our export and
require a rebuild from public sources. The job is written and queued
(`jobs/single_tissue/67_deepmethylation.sbatch`), and Table S5 holds its slot.

We will state the comparison's limits with it: the annotation branch receives
our context features rather than the original study's, so any difference
confounds architecture with features; hyperparameters beyond input geometry
are untuned, so a loss against SilentMethyl is weaker evidence than a win. We
make **no** claim about the published weights, whose training chromosomes
include our test chromosomes 8 and 9 — there is no held-out evaluation of
those weights here. INTERACT and Methven are compared qualitatively (Table S4), for
reasons we can now state precisely, having read both papers in full.

INTERACT takes a 2-kb one-hot DNA sequence and **no context features at all**;
its variant procedure is in silico mutagenesis differencing reference and
alternate predictions, which is structurally identical to ours. It is
therefore the closest methodological analogue to our sequence tower. We do not
retrain it because it is pretrained on ~26 million CpG sites from 179
hippocampal whole-genome bisulfite samples before fine-tuning on arrays, and
the paper shows that pretraining materially helps; no breast corpus of that
scale exists for us, so an unpretrained retrain would compare against a
knowingly weakened version of the published method.

Methven is trained directly on mQTL effect direction and slope (50,190
SNP-CpG pairs from the meQTL EPIC Database, CD4+ T cells), whereas SilentMethyl
learns locus-level methylation and derives allele effects by differencing
predictions. The two therefore answer related questions under different
supervision. We note explicitly that this is a difference in supervision
target, not exposure to our evaluation data: Methven was trained on an
independent cohort and tissue. Its accessibility input is drawn from the
EpiMap repository for the matching cell type rather than from per-participant
measurement, so it is reference data of the same kind we use. We therefore
focus the quantitative comparison on methods that can be trained on the same
locus-level targets and evaluated on the same held-out loci, and describe
Methven's inputs, target and validation strategy in Table S4.

**R3.2 — Practical utility: precision at the top of the ranking.** `[READY]`

Reported, including the unfavourable half. In GENOA, **variant–CpG distance
alone out-ranks the model beyond the top 1%** (2.5× versus 2.2× lift at the
top 5%). In eGTEx the model is better at the top (6.7× versus 4.1× lift at
the top 1–5%). We now describe the prioritisation as distance-aware rather
than distance-independent, in the abstract as well as the Results.

**R3.3 — Individual-level matched genotype and methylation data.** `[OPEN]`
We are determining whether authorised access to matched individual-level data
exists for this cohort. We will not claim an analysis we cannot perform.

**R3.4 — The gating mechanism itself is untested.** `[AWAITING RUN]`
Correct: the manuscript compared fusion against sequence-only and
context-only, which tests whether combining modalities helps, not whether
*gating* is the right way to combine them. We added three alternative
combiners — concatenation, parameter-free mean, and a single learned scalar
weight — reusing the same frozen towers so the comparison isolates the
combiner (`jobs/single_tissue/66_fusion_mechanism_ablation.sbatch`, three
combiners × three seeds). Comparisons will be paired on identical held-out
CpGs at matched seeds. Methods carry a `\pending` marker.

**R3.5 — More extensive matching and higher-confidence mQTL subsets.**
`[READY]`, with one part blocked. The extended matching is reported under
R2.4 and in Table S6. Fine-mapped and linkage-disequilibrium-pruned subsets
could not be constructed because neither cohort's released statistics carry
that annotation; the lead-mQTL subset is the closest available
high-confidence set and is reported.

**R3.6 — Candidate stability and tumour carriers.** `[AWAITING RUN]` for
stability, `[READY]` for carrier counts.

Seed stability is queued with R1.M2a.

On tumour carriers the answer is a limit rather than a result, and it does not
depend on the queued runs. The prioritized variants are somatic and
individually rare: across the 20 candidates, 16 are carried by a single
TCGA-BRCA participant, one by two, one by three and two by five. The
\textit{NCOA2} variant has one carrier. We report these counts, and separately
note that the number of carriers with usable methylation at the relevant probe
may be smaller still, since a carrier must also have passed methylation
quality control at that probe.

With one or a few carriers a carrier-versus-non-carrier comparison is not
interpretable: there is no within-group variance, and a rank among roughly 780
tumours is a descriptive position rather than a test. A single carrier may
still support a descriptive observation, and we report the observed value and
its position in the non-carrier distribution where available, but we do not
attach a hypothesis test to it. Tumour purity, copy number at the locus, and
the possibility that a somatic variant and a methylation change are both
downstream of the same process would confound such a comparison even with more
carriers.

### Minor

**R3.m1 — Abstract reports accuracy but not the external results.** `[READY]`
The abstract now carries the external variant-effect numbers, including the
distance-matched value and the lead-mQTL result that is indistinguishable
from chance.

**R3.m2 — Imputation and leakage.** `[READY]` Methods state that imputation
medians were computed on the training split only.

**R3.m3 — eGTEx significance threshold.** `[READY]` Rationale given in
Methods; threshold sensitivity reported.

**R3.m4 — Figure 1 labels are hard to read.** `[DECISION — BLOCKED]`

The reviewer is objectively right and we can quantify it. `fig1.pdf` is a
1440 × 810 pt export from an external design tool; at text width (523 pt) it
is scaled by 0.363, so its two most common label sizes, 12.0 pt (88 labels)
and 13.3 pt (75 labels), render at **4.4 and 4.8 pt**, with the smallest at
2.6 pt — below the 6 pt most journals require.

No editable source or source data for this figure exists in the repository,
so we cannot fix it by redrawing. Two options, and this needs your decision:

1. **Re-export from the original design file** onto a canvas about three
   times smaller, or with type about three times larger. Preserves the
   existing design. Needs the source file, which you hold outside the repo.
2. **Substitute the TikZ schematic** already in the repository
   (`figures/workflow.tikz`), now built as
   `figures/fig1_tikz_candidate.pdf`. It is drawn at 1:1, so every label
   renders at 6.3 pt or above (measured: 6.3 / 8.4 / 10.5). It is a cleaner
   schematic of the same workflow but **drops the embedded data plots**
   (patient count, median β distribution) the current figure carries, so it is
   not a drop-in replacement.

`main.tex` is unchanged and still includes `fig1.pdf`.

**R3.m5 — Definition of the gate share.** `[READY]` Methods now state that
the gates are unnormalised independent sigmoids and define the reported share
as g_seq / (g_seq + g_ctx).

**R3.m6 — RMSE alongside MAE.** `[READY]` Added to Table S1.

**R3.m7 — Language.** `[READY]` Corrected throughout.

---

## Summary of what still gates submission

| blocker | kind | what clears it |
|---|---|---|
| Six-order gate table (R1.M3, R2.5) | GPU | `55_gate_order.sbatch`, ~8 h |
| Candidate seed stability (R1.M2a, R3.6) | GPU | `65_candidate_seeds.sbatch`, ~2 h |
| Fusion-combiner ablation (R3.4) | GPU | `66_fusion_mechanism_ablation.sbatch` |
| DeepMethylation comparison (R3.1) | data rebuild, then <1 h GPU | `build_data.sh`, then `67_deepmethylation.sbatch` |
| Transfer deciles (R1.M4), probe screen (R1.m2), tumour counts (R3.6) | data rebuild | `build_data.sh` |
| Reviewer 2 citation framing (R2.2) | your decision | — |
| Figure 1 (R3.m4) | your decision | source re-export, or accept the TikZ candidate |
| Matched individual-level data (R3.3) | inventory | access determination |

Start `build_data.sh` on a CPU partition first: four separate items wait on
it and it is the long pole, not the GPU work.
