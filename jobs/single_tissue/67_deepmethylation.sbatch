#!/bin/bash
#SBATCH --job-name=SM_deepmeth
#SBATCH --partition=GPU-shared
#SBATCH --gpus=v100-32:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/single_tissue/deepmeth_%j.out
#SBATCH --error=logs/single_tissue/deepmeth_%j.err
# Revision job: adapted DeepMethylation baseline (script 99).
#
# Answers reviewer 3 major 1 and part of reviewer 2 point 7: a comparison
# against a recent method with similar inputs, rather than only against
# CpGenie and DeepCpG from 2017.
#
# The model is small -- 270,465 parameters, measured -- and a laptop CPU
# reaches ~1,970 examples/s, which projects to about half an hour for ten
# epochs over the 345,359 training loci. On a V100 this is a short job. The
# generous wall time covers data loading and the one-hot encoding of 414-base
# inputs, which the throughput measurement excluded.
#
# PREREQUISITE, and the only real obstacle: data/datafiles_breast_epithelium/
# {train,val,test}.csv must exist. They are NOT in the cluster export. Rebuild
# them with build_data.sh (REPRODUCE.md section 4) before submitting this.
#
# What this comparison is, stated here because it governs how the number may
# be used: the published input geometry is preserved exactly (414 bases, 207
# per flank, central CpG removed), but the annotation branch receives OUR
# context features, not the original study's, which are not reproducible
# against TCGA-BRCA breast epithelium. It is therefore a feature-matched
# adaptation, and any difference confounds architecture with features.
# Hyperparameters beyond the input geometry are untuned, so a loss against
# SilentMethyl is weak evidence while a win is meaningful. No claim is made
# about the published weights: DeepMethylation's published training
# chromosomes include 8 and 9, which are our test split, so evaluating those
# weights here would not be held out.

set -euo pipefail
umask 027
source "${SILENTMETHYL_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"/jobs/single_tissue/_common.sh
cd "$ROOT"

SEED=${SEED:-42}
DATA=data/datafiles_breast_epithelium
OUT=checkpoints_revision/deepmethylation_seed${SEED}
RESULTS=$ABL/deepmethylation/seed${SEED}
STAMP=logs/single_tissue/stamp_67_$SLURM_JOB_ID

for f in "$DATA/train.csv" "$DATA/val.csv" "$DATA/test.csv"; do
  if [ ! -s "$f" ]; then
    echo "STOP: $f is missing. The cluster export does not contain the split" >&2
    echo "CSVs; rebuild data/ with build_data.sh (REPRODUCE.md section 4)." >&2
    exit 1
  fi
done

stamp_start "$STAMP"
require_cuda
echo "[*] host $(hostname)  seed ${SEED}  $(date -u +%FT%TZ)"

echo "--- geometry checks and throughput, before spending the allocation ---"
$PY -u scripts/99_deepmethylation_baseline.py selftest \
    --output-dir "$ABL/deepmethylation"

echo "--- training the adapted baseline ---"
$PY -u scripts/99_deepmethylation_baseline.py train \
    --train-path "$DATA/train.csv" \
    --val-path "$DATA/val.csv" \
    --save-dir "$OUT" \
    --seed ${SEED} \
    --epochs 10 \
    --device cuda

echo "--- scoring, paired against our fusion predictions on common probes ---"
# --compare-to is guarded: script 99 reads it with pd.read_csv and a missing
# file would raise an unhandled FileNotFoundError, which under `set -e` would
# abort the job BEFORE the DDM step below. The paired comparison is the
# optional part; the DDM scoring is the part reviewer 3 actually asked for.
COMPARE=""
if [ -s "$ABL/seed${SEED}/fusion/predictions.csv" ]; then
  COMPARE="--compare-to $ABL/seed${SEED}/fusion/predictions.csv"
else
  echo "WARN: $ABL/seed${SEED}/fusion/predictions.csv absent; skipping the" >&2
  echo "      paired comparison. Re-run 13_test_model.py to produce it." >&2
fi
$PY -u scripts/99_deepmethylation_baseline.py score \
    --test-path "$DATA/test.csv" \
    --weights-path "$OUT/best_weights.pth" \
    $COMPARE \
    --output-dir "$RESULTS" \
    --device cuda

echo "--- DDM variant scoring: the contested task, not just baseline accuracy ---"
# DeepMethylation's published variant module (Delta DeepMethylation) is a
# forward-pass difference between the reference and alternate allele, which is
# structurally the same procedure SilentMethyl uses. Scoring it on the SAME
# external pairs turns R3.1 from a baseline-accuracy footnote into a modern
# head-to-head on variant effects.
#
# Coverage limit, measured in advance from the exported tables: the published
# input reaches only 207 bp either side of the CpG, so of 66,495 GENOA pairs
# 27,688 are scoreable (3,640 of them significant), and of 76,893 eGTEx pairs
# 32,157 (449 significant). That is ~90% of GENOA's significant pairs, so the
# comparison is well powered -- but every comparison against SilentMethyl MUST
# be restricted to the pairs both models can score. ddm_summary.json records
# the counters.
for COHORT in genoa egtex; do
  PAIRS=data/${COHORT}_scoring_input.csv
  if [ ! -s "$PAIRS" ]; then
    echo "WARN: $PAIRS absent; skipping ${COHORT} DDM scoring" >&2
    continue
  fi
  $PY -u scripts/99_deepmethylation_baseline.py delta \
      --pairs-path "$PAIRS" \
      --probe-source "$DATA/test.csv" \
      --weights-path "$OUT/best_weights.pth" \
      --output-dir "$RESULTS/ddm_${COHORT}" \
      --device cuda
done

check_no_clobber "$STAMP"
echo "[*] key outputs:"
echo "    $RESULTS/test_metrics.json      (beta MAE, RMSE, thresholded AUROC)"
echo "    $RESULTS/paired_comparison.json (paired on identical probes)"
echo "    $RESULTS/ddm_{genoa,egtex}/ddm_pair_scores.csv  (variant effects)"
echo "    $RESULTS/ddm_{genoa,egtex}/ddm_summary.json      (coverage counters)"
echo "[*] if this seed looks informative, run seeds 43 and 44 with SEED=43/44"
echo "    before quoting any ordering against the gated model: one seed cannot"
echo "    be compared against a three-seed mean."
echo "=== deepmethylation seed ${SEED} done $(date -u +%FT%TZ) ==="
