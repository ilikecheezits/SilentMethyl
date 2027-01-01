#!/bin/bash
#SBATCH --job-name=SM_fuse_abl
#SBATCH --partition=GPU-shared
#SBATCH --gpus=v100-32:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-8
#SBATCH --output=logs/single_tissue/fuse_abl_%A_%a.out
#SBATCH --error=logs/single_tissue/fuse_abl_%A_%a.err
# Revision job: is the GATED combiner doing anything that a simpler combiner
# would not? One array task per alternative (scripts 12 and 13).
#
# Answers reviewer 3 major 4. The manuscript compares fusion against
# sequence-only and context-only, which shows that combining the two
# modalities helps, but never against a simpler way of combining them, so the
# gating mechanism itself is untested.
#
# Nine tasks: three combiners x three seeds, so the comparison against the
# gated model is seed-matched rather than one run against a three-seed mean.
#   combiner = task / 3   0 concat  the two representations concatenated,
#                                   then the MLP head
#                         1 mean    parameter-free average, no learned mixing
#                         2 scalar  one learned mixing weight, shared by all
#   seed     = 42 + task % 3
#
# Each reuses the SAME frozen sequence and context towers as the published
# gated model, and retrains only the fusion stage, so the comparison isolates
# the combiner. Fusion training is 10 epochs with the towers frozen, which is
# the cheap stage: expect a few hours, not the days a tower would take.
#
# Comparison rule, which matters more than the runs: compare gated against
# each simpler combiner with PAIRED differences on identical held-out CpGs at
# the SAME seed, then summarise across the three seed-matched differences. Do
# not compare a single number against a three-seed mean, and do not treat the
# gated model's seed-to-seed standard deviation (+-0.0037 beta MAE, table S1)
# as an equivalence margin: it describes run-to-run spread, not the precision
# of a difference, and a difference smaller than it may still be consistent.

set -eo pipefail
umask 027
cd "${SILENTMETHYL_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source jobs/single_tissue/_common.sh

MODES=("concat" "mean" "scalar")
SEEDS=(42 43 44)
MODE="${MODES[$(( SLURM_ARRAY_TASK_ID / 3 ))]}"
SEED="${SEEDS[$(( SLURM_ARRAY_TASK_ID % 3 ))]}"
TRAIN=data/datafiles_breast_epithelium/train.csv
VAL=data/datafiles_breast_epithelium/val.csv
TOWERS=checkpoints_journal/seed${SEED}
OUT=checkpoints_revision/fusion_${MODE}_seed${SEED}
RESULTS=$ABL/fusion_mechanism_ablation/${MODE}/seed${SEED}
# Per-task stamp: a single shared stamp file would race across the nine
# concurrent array tasks. OUT and RESULTS both carry MODE and SEED, so the
# tasks already write to disjoint paths; this guards against writes landing
# outside results/journal/ablation_breast_epithelium altogether.
STAMP=logs/single_tissue/stamp_66_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}

stamp_start "$STAMP"
require_cuda

for f in "${TRAIN}" "${VAL}" \
         "${TOWERS}/sequence/best_weights.pth" \
         "${TOWERS}/epi/best_weights.pth"; do
  [ -s "$f" ] || { echo "STOP: missing ${f}" >&2; exit 1; }
done
if [ -s "${OUT}/best_weights.pth" ]; then
  echo "STOP: ${OUT}/best_weights.pth exists; refusing to overwrite." >&2
  exit 2
fi

echo "[*] host $(hostname)  mode ${MODE}  $(date -u +%FT%TZ)"

echo "--- training the ${MODE} combiner on the published frozen towers ---"
$PY -u scripts/12_train_fusion.py \
    --train_path "${TRAIN}" --val_path "${VAL}" \
    --sequence_weights "${TOWERS}/sequence/best_weights.pth" \
    --epi_weights "${TOWERS}/epi/best_weights.pth" \
    --fusion_mode "${MODE}" \
    --save_dir "${OUT}" --seed ${SEED}

echo "--- baseline methylation metrics on the held-out chromosomes ---"
$PY -u scripts/13_test_model.py \
    --model fusion \
    --fusion_mode "${MODE}" \
    --seed ${SEED} \
    --test_path data/datafiles_breast_epithelium/test.csv \
    --weights_path "${OUT}/best_weights.pth" \
    --output_dir "${RESULTS}"

echo "[*] compare against the published gated numbers in table S1:"
echo "    gated seed 42 is the fusion row of"
echo "    $ABL/seed42/fusion/ ; this run is ${RESULTS}"
echo "=== fusion ablation ${MODE} done $(date -u +%FT%TZ) ==="

check_no_clobber "$STAMP"
