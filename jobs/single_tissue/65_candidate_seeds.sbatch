#!/bin/bash
#SBATCH --job-name=SM_cand_seeds
#SBATCH --partition=GPU-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=v100-32:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/single_tissue/cand_seeds_%j.out
#SBATCH --error=logs/single_tissue/cand_seeds_%j.err
# Revision job: score the 440 synonymous candidates with all three trained
# seeds and measure how stable the ranking is (scripts 60 and 61).
#
# Answers reviewer 1 major 2, reviewer 2 point 6, reviewer 3 major 6 and
# minor 6 -- every reviewer asked for this, and the manuscript itself lists it
# as an open item, so it is the single highest-priority run here.
#
# The published screen used seed 42 alone. Both scripts already take multiple
# seeds, so no code change was needed: script 60 writes one
# seed<N>/candidate_scores.csv per seed, and script 61 turns those into
# top-k overlap, per-variant sign consistency and a consensus ranking.
#
# Cost: scoring 440 variants x 2 alleles x 2 orientations is small next to the
# external cohorts; expect well under an hour per seed. The wall time is
# generous because the checkpoint load dominates.
#
# Output goes to a revision directory so the published seed-42 screen stays
# in place for comparison.

set -euo pipefail
umask 027
source "${SILENTMETHYL_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"/jobs/single_tissue/_common.sh
cd "$ROOT"

OUT=$ABL/candidates_r1
STAMP=logs/single_tissue/stamp_65_$SLURM_JOB_ID
stamp_start "$STAMP"
require_cuda

echo "[*] host $(hostname)  $(date -u +%FT%TZ)"

echo "[*] scoring candidates for seeds 42 43 44"
$PY -u scripts/60_candidate_background.py \
  --input-csv "$COHORT" \
  --seeds 42 43 44 \
  --weights-template "$FUSION_W" \
  --output-dir "$OUT"

echo "[*] cross-seed stability of the ranking"
$PY -u scripts/61_candidate_stability.py \
  --seeds 42 43 44 \
  --scores-template "$OUT/seed{seed}/candidate_scores.csv" \
  --top-k 10 20 50 \
  --output-dir "$OUT/stability"

# Pull out the one variant the manuscript names, per seed, which is what
# reviewer 1 asked for in so many words: its rank and signed predicted change
# in each run rather than only the consensus.
echo "[*] per-seed record for the NCOA2 candidate"
$PY -u - <<'PYEOF'
import pandas as pd
from pathlib import Path

out = Path("results/journal/ablation_breast_epithelium/candidates_r1")
rows = []
for seed in (42, 43, 44):
    frame = pd.read_csv(out / f"seed{seed}" / "candidate_scores.csv")
    frame["Absolute_Delta_Beta"] = frame["Predicted_Delta_Beta"].abs()
    frame["Rank"] = frame["Absolute_Delta_Beta"].rank(
        method="first", ascending=False).astype(int)
    hit = frame[frame["Variant_UID"].astype(str).str.contains("70148394", na=False)]
    if hit.empty:
        print(f"[!] seed {seed}: the NCOA2 variant was not found; "
              "check Variant_UID formatting")
        continue
    record = hit.iloc[0]
    rows.append({
        "Seed": seed,
        "Variant_UID": record["Variant_UID"],
        "Rank_Of_440": int(record["Rank"]),
        "Predicted_Delta_Beta": float(record["Predicted_Delta_Beta"]),
        "Absolute_Delta_Beta": float(record["Absolute_Delta_Beta"]),
    })
if rows:
    table = pd.DataFrame(rows)
    target = out / "stability" / "ncoa2_per_seed.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(target, index=False)
    print(table.to_string(index=False))
    print(f"[*] wrote {target}")
PYEOF

echo "--- tumour carriers of the prioritized candidates (R3.6) ---"
# The ~780 primary-tumour columns live in the SAME
# TCGA-BRCA.methylation450.tsv.gz that build_data.sh already downloads, so no
# extra retrieval is needed. build_tcga_tumor_cohort.py writes two cohorts and
# reports the participant overlap with the training normals; prefer the
# unpaired one for any carrier who also contributed a training normal, since
# such a carrier is not independent of the model.
#
# The inferential limit is already known and does not depend on this step:
# of the 20 candidates, 16 have a single carrier, one has two, one has three
# and two have five. No carrier-versus-non-carrier test is available at those
# counts, and script 94 refuses to emit one.
#
# What this step does and does NOT produce: build_tcga_tumor_cohort.py writes
# AGGREGATED columns (median beta across tumours), not one column per barcode,
# so script 94 will emit carrier counts and log that per-carrier beta is
# unavailable. Per-carrier values would need the raw
# TCGA-BRCA.methylation450.tsv.gz read in chunks, which is deliberately not
# implemented: at one carrier per candidate it would buy no inference.
if [ ! -s data/external/tcga_tumor/tcga_tumor_all.csv ]; then
  $PY -u data/build_tcga_tumor_cohort.py || \
    echo "WARN: tumour cohort build failed; carrier counts still stand" >&2
fi
for COHORT in tcga_tumor_unpaired tcga_tumor_all; do
  if [ -s "data/external/tcga_tumor/${COHORT}.csv" ]; then
    $PY -u scripts/94_tumour_carrier_methylation.py \
        --tumour-cohort "data/external/tcga_tumor/${COHORT}.csv" \
        --output-dir "$OUT/tumour_carriers/${COHORT}"
  fi
done

check_no_clobber "$STAMP"
echo "[*] key outputs:"
echo "    $OUT/stability/pairwise_run_stability.csv   (top-10/20/50 overlap)"
echo "    $OUT/stability/candidate_run_consensus.csv  (consensus ranking)"
echo "    $OUT/stability/ncoa2_per_seed.csv           (the named candidate)"
echo "    $OUT/tumour_carriers/*/carrier_methylation.csv  (R3.6, descriptive only)"
echo "=== candidate seeds done $(date -u +%FT%TZ) ==="
