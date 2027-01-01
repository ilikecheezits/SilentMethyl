#!/bin/bash
#SBATCH --job-name=SM_gate_order
#SBATCH --partition=GPU-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=v100-32:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/mechanism/gate_order_%j.out
#SBATCH --error=logs/mechanism/gate_order_%j.err
# Revision job: re-run the gate-decomposition instrument so it writes all eight
# vertices of the swap lattice, then recompute the decomposition along all six
# orders (scripts 54 and 97).
#
# Answers reviewer 1 major 3, reviewer 2 point 5, reviewer 3 major 4.
#
# Why the re-run is needed: the published tables hold five of the eight
# vertices. That is enough for the manuscript's single order and for the
# two-way sequence-against-gate comparison, but not for the three-way orders
# that begin by moving a gate. The three extra vertices cost three additional
# prediction-head evaluations on tensors already in memory, with no extra
# DNABERT-2 forward pass, so expect runtime close to the original instrument
# run: roughly 3-4 h per cohort on one V100.
#
# Output goes to a SEPARATE directory, so the tables behind the submitted
# manuscript stay untouched and the two can be compared.

set -euo pipefail
umask 027
cd "${SILENTMETHYL_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source jobs/mechanism/_common.sh

OUT="${ABL}/gate_decomposition_r1"
PUBLISHED="${ABL}/gate_decomposition"

STAMP=$(mktemp)
trap 'rm -f "$STAMP"' EXIT
stamp_start "$STAMP"
require_cuda

echo "[*] host $(hostname)  $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

for C in genoa egtex; do
  REF="${ABL}/${C}_variant_scoring/heldout/fusion/seed42/pair_scores.csv"
  echo "[*] instrumenting ${C} with the full vertex lattice"
  $PY -u scripts/54_gate_decomposition.py instrument \
      --cohort "${C}" \
      --seed 42 \
      --weights-template "${FUSION_W}" \
      --split-template "${SPLITS}" \
      --reference-pair-scores "${REF}" \
      --device cuda --batch-size 32 \
      --output-dir "${OUT}"
done

# Reaching this point means the instrument reproduced the published predicted
# effects to within 1e-4 on both cohorts: it refuses to continue otherwise.
# So the extra vertices were added without disturbing the model's output.

echo "[*] decomposition along all six orders"
$PY -u scripts/97_gate_order_permutation.py \
    --instrumented \
      "genoa=${OUT}/genoa/seed42/instrumented_pairs.csv" \
      "egtex=${OUT}/egtex/seed42/instrumented_pairs.csv" \
    --bootstrap-draws 1000 \
    --output-dir "${OUT}/order_permutation"

# The same analysis on the published five-vertex tables yields the two-way
# split only. Its combined-gate share should match the new run's
# sequence-first order, which is the check that nothing moved.
echo "[*] cross-check against the published tables"
$PY -u scripts/97_gate_order_permutation.py \
    --instrumented "genoa=${PUBLISHED}/genoa/seed42/instrumented_pairs.csv" \
    --bootstrap-draws 1000 \
    --output-dir "${OUT}/order_permutation_published_check"

check_no_clobber "$STAMP" "${OUT}"
echo "[*] key outputs:"
echo "    ${OUT}/order_permutation/order_permutation_components.csv"
echo "    ${OUT}/order_permutation/shapley_attribution.csv"
echo "    ${OUT}/order_permutation/order_permutation_summary.json"
echo "=== gate order done $(date -u +%FT%TZ) ==="
