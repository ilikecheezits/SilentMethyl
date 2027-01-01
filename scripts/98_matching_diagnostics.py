#!/usr/bin/env python3
"""Matched-control diagnostics and extended matching (R2.4, R3.5).

The manuscript matches significant to control variant--CpG pairs on
variant--CpG distance alone and reports a pooled AUROC. Reviewers 2 and 3
both ask whether that is enough: other properties differ between significant
and nonsignificant pairs, and a residual imbalance in any of them could carry
the remaining discrimination.

This script does four things.

1. BALANCE DIAGNOSTICS. Standardised mean differences between significant and
   control pairs for every covariate we can join, before and after matching,
   with the retained counts and the amount of control reuse. An SMD above 0.1
   is the usual flag for residual imbalance.

2. EXTENDED MATCHING. Greedy 1:1 matching on distance plus any combination of
   minor allele frequency, baseline methylation, substitution class and CpG
   island context, using a caliper per covariate. Reports common support: how
   many significant pairs have no admissible control at all, which is the
   number that decides whether a matched analysis is still representative.

3. PERMUTATION NULL THAT RESPECTS THE MATCHING *AND* THE CLUSTERING. Labels
   are flipped within matched pairs, never across the cohort, because a
   cohort-wide permutation destroys the matching. But flipping each pair
   independently is also wrong here: 66% of significant GENOA pairs share a
   CpG with another pair and 28% share a variant, so pairs are not
   independent, and independent flips understate the null variance. The flip
   is therefore drawn once per 1-Mb block and applied to every pair in that
   block, which is the standard cluster-level sign-flip null. The
   independent-flip p-value is reported beside it, clearly labelled as
   anti-conservative, so the gap between the two is visible rather than
   hidden.

4. THRESHOLD SENSITIVITY, keeping each cohort's own published threshold as
   the primary and reporting alternatives alongside.

Covariates, and an honest account of what each one is
  distance_bp      exact, from the pair tables
  maf              eGTEx 'maf'; GENOA 'af_genoa' is an allele frequency that
                   is folded to a minor allele frequency here
  substitution     REF>ALT collapsed to transition or transversion
  cgi_position     Island / N_Shore / S_Shore / N_Shelf / S_Shelf / open sea,
                   joined on probeID from the HM450 CpG-island manifest
  baseline_beta    two variants, reported separately because neither is ideal:
                     observed  TCGA breast cohort-median beta at the same
                               probe. Correct tissue for eGTEx breast, WRONG
                               tissue for GENOA whole blood, and available
                               only for probes in our test split.
                     predicted the model's own REF-allele beta. Available
                               everywhere but model derived, so matching on
                               it partially conditions on the thing being
                               evaluated. Use it as a sensitivity, not as the
                               primary.
  gc_content       NOT AVAILABLE. Local sequence composition needs the
                   reference sequence at each pair, and neither hg38 nor any
                   per-pair sequence is in the cluster export. The script
                   accepts a --sequence-composition-csv with probeID and a
                   gc_content column and will include it automatically once
                   data/ is rebuilt; until then its absence is recorded in
                   the summary rather than silently ignored.
  ld / fine-mapped NOT AVAILABLE. Neither cohort's released statistics carry
                   LD or fine-mapping annotation in the exported tables. The
                   lead-mQTL subset is the closest available high-confidence
                   set and is analysed by 70_mqtl_positive_control.py.

Nothing here is causal adjustment: matching on observed covariates cannot
rule out confounding by anything unmeasured, and association significance is
a proxy for a causal methylation effect.
"""

from __future__ import annotations

import argparse
import json
import hashlib
import logging
import os
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

LOGGER = logging.getLogger("matching_diagnostics")

BLOCK_BP = 1_000_000
SEEDS = (42, 43, 44)
DEFAULT_SIGNIFICANCE = {"genoa": 5e-8, "egtex": 1.483e-5}
PURINES, PYRIMIDINES = {"A", "G"}, {"C", "T"}

# Caliper per covariate: the largest difference allowed inside a matched pair.
DEFAULT_CALIPERS = {
    "distance_bp": 10.0,
    "maf": 0.05,
    "baseline_beta": 0.10,
    "gc_content": 0.05,
}
EXACT_COVARIATES = ("substitution", "cgi_position")


def stable_seed(*parts) -> int:
    """A reproducible seed from the given parts.

    Python's built-in hash() is randomised per process for str, so using it
    here made the matched set differ between runs of the same command. A
    digest of the joined parts is stable across processes and machines.
    """
    key = "\x1f".join(str(p) for p in parts).encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=4).digest(), "big")


def atomic_csv(frame: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def atomic_json(payload: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w") as handle:
        json.dump(_json_safe(payload), handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    os.replace(temporary, path)


# --------------------------------------------------------------------------
# covariate assembly
# --------------------------------------------------------------------------
def substitution_class(ref: str, alt: str) -> str:
    ref, alt = str(ref).upper(), str(alt).upper()
    if ref not in "ACGT" or alt not in "ACGT" or ref == alt:
        return "other"
    both_purine = ref in PURINES and alt in PURINES
    both_pyrimidine = ref in PYRIMIDINES and alt in PYRIMIDINES
    return "transition" if (both_purine or both_pyrimidine) else "transversion"


def load_island_manifest(path: Path | None) -> pd.DataFrame | None:
    if path is None or not Path(path).exists():
        return None
    frame = pd.read_csv(path, sep="\t", usecols=["probeID", "CGI", "CGIposition"],
                        low_memory=False)
    frame["cgi_position"] = (frame["CGIposition"].fillna("open_sea")
                             .replace({"NA": "open_sea"}).astype(str))
    return frame[["probeID", "cgi_position"]].drop_duplicates("probeID")


def assemble(frame: pd.DataFrame, cohort: str, significance: float,
             island: pd.DataFrame | None, observed_beta: pd.DataFrame | None,
             composition: pd.DataFrame | None) -> pd.DataFrame:
    frame = frame.copy()
    pvalue = "p_wald" if "p_wald" in frame else "pvalue"
    frame["_pvalue"] = pd.to_numeric(frame[pvalue], errors="coerce")
    frame["significant"] = (frame["_pvalue"] < significance).astype(int)
    frame["_block"] = (frame["cpg_chr"].astype(str) + ":"
                       + (frame["cpg_pos_hg38"] // BLOCK_BP).astype(int).astype(str))
    frame["distance_bp"] = pd.to_numeric(frame["abs_distance_bp"], errors="coerce")

    # Minor allele frequency. GENOA releases an allele frequency that may be
    # above 0.5, so fold it; eGTEx releases a MAF already.
    if "maf" in frame:
        frame["maf"] = pd.to_numeric(frame["maf"], errors="coerce")
    elif "af_genoa" in frame:
        allele_frequency = pd.to_numeric(frame["af_genoa"], errors="coerce")
        frame["maf"] = np.minimum(allele_frequency, 1.0 - allele_frequency)
    else:
        frame["maf"] = np.nan

    frame["substitution"] = [substitution_class(r, a)
                             for r, a in zip(frame["Ref"], frame["Alt"])]
    frame["baseline_beta_predicted"] = pd.to_numeric(
        frame.get("WT_Beta_RC_Avg"), errors="coerce")

    if island is not None:
        frame = frame.merge(island, on="probeID", how="left")
        frame["cgi_position"] = frame["cgi_position"].fillna("unannotated")
    else:
        frame["cgi_position"] = "unavailable"

    if observed_beta is not None:
        frame = frame.merge(observed_beta, on="probeID", how="left")
    else:
        frame["baseline_beta_observed"] = np.nan

    if composition is not None:
        frame = frame.merge(composition, on="probeID", how="left")
    else:
        frame["gc_content"] = np.nan

    for column in ("creates_cpg", "destroys_cpg"):
        frame[column] = frame[column].astype(str).str.lower().isin({"true", "1", "yes"})
    return frame[~(frame["creates_cpg"] | frame["destroys_cpg"])]


# --------------------------------------------------------------------------
# balance
# --------------------------------------------------------------------------
def standardised_mean_difference(treated: np.ndarray, control: np.ndarray) -> float:
    treated = treated[np.isfinite(treated)]
    control = control[np.isfinite(control)]
    if len(treated) < 2 or len(control) < 2:
        return float("nan")
    pooled = np.sqrt((np.var(treated, ddof=1) + np.var(control, ddof=1)) / 2.0)
    if pooled < 1e-12:
        return 0.0
    return float((treated.mean() - control.mean()) / pooled)


def balance_table(frame: pd.DataFrame, stage: str, numeric: Sequence[str],
                  categorical: Sequence[str], **context) -> list[dict]:
    rows = []
    treated = frame[frame["significant"] == 1]
    control = frame[frame["significant"] == 0]
    for column in numeric:
        if column not in frame:
            continue
        t = treated[column].to_numpy(float)
        c = control[column].to_numpy(float)
        smd = standardised_mean_difference(t, c)
        rows.append({**context, "stage": stage, "covariate": column,
                     "type": "numeric", "level": "",
                     "significant_mean": float(np.nanmean(t)) if len(t) else np.nan,
                     "control_mean": float(np.nanmean(c)) if len(c) else np.nan,
                     "smd": smd,
                     "imbalanced_abs_smd_gt_0.1": bool(abs(smd) > 0.1)
                                                   if np.isfinite(smd) else None,
                     "n_significant": int(len(t)), "n_control": int(len(c)),
                     "n_significant_missing": int(np.isnan(t).sum()),
                     "n_control_missing": int(np.isnan(c).sum())})
    for column in categorical:
        if column not in frame:
            continue
        for level in sorted(set(frame[column].dropna().astype(str))):
            t = (treated[column].astype(str) == level).to_numpy(float)
            c = (control[column].astype(str) == level).to_numpy(float)
            smd = standardised_mean_difference(t, c)
            rows.append({**context, "stage": stage, "covariate": column,
                         "type": "categorical", "level": level,
                         "significant_mean": float(t.mean()) if len(t) else np.nan,
                         "control_mean": float(c.mean()) if len(c) else np.nan,
                         "smd": smd,
                         "imbalanced_abs_smd_gt_0.1": bool(abs(smd) > 0.1)
                                                       if np.isfinite(smd) else None,
                         "n_significant": int(len(t)), "n_control": int(len(c)),
                         "n_significant_missing": 0, "n_control_missing": 0})
    return rows


# --------------------------------------------------------------------------
# matching
# --------------------------------------------------------------------------
def greedy_match(frame: pd.DataFrame, covariates: Sequence[str],
                 calipers: dict, rng: np.random.Generator,
                 with_replacement: bool = False) -> tuple[pd.DataFrame, dict]:
    """1:1 greedy matching on exact strata plus numeric calipers.

    Significant pairs are processed in random order. Controls are grouped by
    the exact covariates, then within a group the closest admissible control
    on the numeric covariates is taken, scored by the largest caliper-scaled
    deviation so no single covariate can drift while another compensates.
    """
    exact = [c for c in covariates if c in EXACT_COVARIATES]
    numeric = [c for c in covariates if c not in EXACT_COVARIATES]

    treated = frame[frame["significant"] == 1]
    controls = frame[frame["significant"] == 0]
    usable = treated.dropna(subset=numeric) if numeric else treated
    control_pool = controls.dropna(subset=numeric) if numeric else controls

    # Controls are grouped by the exact covariates and, inside each group,
    # sorted by the primary numeric covariate so that only candidates within
    # its caliper are examined. Scanning every control for every significant
    # pair is O(treated x controls) and took tens of minutes on GENOA; the
    # sorted window makes it near linear.
    primary = numeric[0] if numeric else None

    def keys_of(frame_in: pd.DataFrame) -> np.ndarray:
        if not exact:
            return np.zeros(len(frame_in), dtype=object)
        return (frame_in[exact].astype(str)
                .agg("\x1f".join, axis=1).to_numpy(dtype=object))

    control_keys = keys_of(control_pool)
    control_index = control_pool.index.to_numpy()
    control_values = {c: control_pool[c].to_numpy(float) for c in numeric}

    buckets: dict[object, dict] = {}
    for bucket_key in np.unique(control_keys):
        rows = np.flatnonzero(control_keys == bucket_key)
        if primary is not None:
            order = np.argsort(control_values[primary][rows], kind="stable")
            rows = rows[order]
            buckets[bucket_key] = {
                "rows": rows,
                "sorted_primary": control_values[primary][rows],
            }
        else:
            buckets[bucket_key] = {"rows": rows, "sorted_primary": None}

    treated_keys = keys_of(usable)
    treated_position = {index: i for i, index in enumerate(usable.index)}

    chosen_treated, chosen_control = [], []
    used: dict[int, int] = {}
    unmatched_no_stratum = 0
    unmatched_no_caliper = 0

    for index in rng.permutation(usable.index.to_numpy()):
        row = usable.loc[index]
        bucket = buckets.get(treated_keys[treated_position[index]])
        if bucket is None or len(bucket["rows"]) == 0:
            unmatched_no_stratum += 1
            continue
        rows = bucket["rows"]
        if primary is not None:
            caliper = calipers.get(primary, np.inf)
            target = float(row[primary])
            low = np.searchsorted(bucket["sorted_primary"], target - caliper, "left")
            high = np.searchsorted(bucket["sorted_primary"], target + caliper, "right")
            rows = rows[low:high]
        best, best_score = None, np.inf
        for candidate_row in rows:
            candidate = control_index[candidate_row]
            if not with_replacement and candidate in used:
                continue
            score = 0.0
            admissible = True
            for covariate in numeric:
                caliper = calipers.get(covariate, np.inf)
                delta = abs(float(row[covariate])
                            - control_values[covariate][candidate_row])
                if delta > caliper:
                    admissible = False
                    break
                score = max(score, delta / caliper if np.isfinite(caliper) else 0.0)
            if admissible and score < best_score:
                best, best_score = candidate, score
                if best_score == 0.0:
                    break  # an exact match cannot be improved on
        if best is None:
            unmatched_no_caliper += 1
            continue
        used[best] = used.get(best, 0) + 1
        chosen_treated.append(index)
        chosen_control.append(best)

    if not chosen_treated:
        return frame.iloc[0:0].assign(_match_id=pd.Series(dtype=int)), {
            "matched_pairs": 0,
            "significant_eligible": int(len(usable)),
            "unmatched_no_exact_stratum": unmatched_no_stratum,
            "unmatched_no_caliper_match": unmatched_no_caliper,
        }

    matched = pd.concat([frame.loc[chosen_treated], frame.loc[chosen_control]])
    matched["_match_id"] = list(range(len(chosen_treated))) * 2
    diagnostics = {
        "matched_pairs": int(len(chosen_treated)),
        "significant_total": int(len(treated)),
        "significant_eligible_after_missingness": int(len(usable)),
        "significant_dropped_for_missing_covariates":
            int(len(treated) - len(usable)),
        "control_pool": int(len(control_pool)),
        "unmatched_no_exact_stratum": unmatched_no_stratum,
        "unmatched_no_caliper_match": unmatched_no_caliper,
        "common_support_fraction":
            float(len(chosen_treated) / len(treated)) if len(treated) else np.nan,
        "distinct_controls_used": int(len(used)),
        "control_reuse_max": int(max(used.values())),
        "control_reuse_mean": float(np.mean(list(used.values()))),
        "with_replacement": bool(with_replacement),
        "exact_covariates": exact,
        "caliper_covariates": {c: calipers.get(c) for c in numeric},
    }
    return matched, diagnostics


# --------------------------------------------------------------------------
# inference
# --------------------------------------------------------------------------
def pooled_auroc(frame: pd.DataFrame, column: str) -> float:
    labels = frame["significant"].to_numpy(int)
    scores = frame[column].abs().to_numpy(float)
    keep = np.isfinite(scores)
    if len(np.unique(labels[keep])) < 2:
        return float("nan")
    return float(roc_auc_score(labels[keep], scores[keep]))


def matched_pair_arrays(frame: pd.DataFrame, column: str
                        ) -> tuple[np.ndarray, np.ndarray]:
    """(significant, control) magnitudes, one row per intact matched pair.

    Vectorised, because this runs once per bootstrap draw and a per-group
    Python loop over several thousand pairs dominated the script.
    """
    match = frame["_match_id"].to_numpy()
    label = frame["significant"].to_numpy(int)
    magnitude = frame[column].abs().to_numpy(float)
    keep = np.isfinite(magnitude)
    match, label, magnitude = match[keep], label[keep], magnitude[keep]
    if match.size == 0:
        return np.empty(0), np.empty(0)
    order = np.lexsort((label, match))
    match, label, magnitude = match[order], label[order], magnitude[order]
    starts = np.flatnonzero(np.r_[True, match[1:] != match[:-1]])
    sizes = np.diff(np.r_[starts, match.size])
    # A bootstrap draw can repeat a block, so a _match_id may appear more than
    # once; keep only the intact control-then-significant couples lexsort made.
    usable = starts[(sizes % 2 == 0) & (sizes >= 2)]
    if usable.size == 0:
        return np.empty(0), np.empty(0)
    valid = (label[usable] == 0) & (label[usable + 1] == 1)
    return magnitude[usable + 1][valid], magnitude[usable][valid]


def within_pair_concordance(frame: pd.DataFrame, column: str) -> float:
    significant, control = matched_pair_arrays(frame, column)
    if significant.size == 0:
        return float("nan")
    wins = np.where(significant > control, 1.0,
                    np.where(significant == control, 0.5, 0.0))
    return float(wins.mean())


def within_pair_permutation(frame: pd.DataFrame, column: str, draws: int,
                            rng: np.random.Generator) -> dict:
    """Null from flipping labels inside matched pairs, clustered by block.

    Permuting labels across the whole cohort would break the matching. But
    flipping every pair independently assumes pairs are independent, and they
    are not: most matched pairs share a CpG or a variant with another pair, so
    independent flips give a null that is too tight and a p-value that is too
    small. The primary null therefore draws ONE flip per 1-Mb block and applies
    it to every pair in that block, so pairs that share loci move together.

    Both are returned. The block-level value is the one to report; the
    independent-pair value is kept only to show how much the clustering
    matters, and is labelled anti-conservative.
    """
    observed = within_pair_concordance(frame, column)
    significant, control = matched_pair_arrays(frame, column)
    if significant.size == 0:
        return {"observed": observed, "permutation_p": None, "draws": 0}

    # Block label per retained pair, in the same order matched_pair_arrays
    # returns them, so flips can be applied per block.
    match = frame["_match_id"].to_numpy()
    magnitude = frame[column].abs().to_numpy(float)
    keep = np.isfinite(magnitude)
    order = np.lexsort((frame["significant"].to_numpy(int)[keep], match[keep]))
    block_col = "_pair_block" if "_pair_block" in frame else "_block"
    blocks_sorted = frame[block_col].to_numpy()[keep][order]
    match_sorted = match[keep][order]
    starts = np.flatnonzero(np.r_[True, match_sorted[1:] != match_sorted[:-1]])
    sizes = np.diff(np.r_[starts, match_sorted.size])
    usable = starts[(sizes % 2 == 0) & (sizes >= 2)]
    labels_sorted = frame["significant"].to_numpy(int)[keep][order]
    valid = (labels_sorted[usable] == 0) & (labels_sorted[usable + 1] == 1)
    # Key the block on the SIGNIFICANT member (index usable + 1), not the
    # control. The control differs between matching schemes, so keying on it
    # made the block count swing with the scheme -- 16 against 139 for eGTEx
    # between distance-only and distance+MAF -- which is an artefact of which
    # control was drawn rather than of the clustering being modelled. The
    # significant set is fixed across schemes, so its blocks are the stable and
    # meaningful unit here.
    pair_blocks = blocks_sorted[usable + 1][valid]   # already pair-level
    if pair_blocks.size != significant.size:      # defensive: keep them aligned
        pair_blocks = np.arange(significant.size)

    codes, block_index = np.unique(pair_blocks, return_inverse=True)

    def concordance_from(treated_side, control_side) -> float:
        return float(np.mean(np.where(treated_side > control_side, 1.0,
                                      np.where(treated_side == control_side,
                                               0.5, 0.0))))

    block_null, independent_null = [], []
    for _ in range(draws):
        flip = (rng.random(len(codes)) < 0.5)[block_index]
        block_null.append(concordance_from(
            np.where(flip, control, significant),
            np.where(flip, significant, control)))
        flip_i = rng.random(significant.size) < 0.5
        independent_null.append(concordance_from(
            np.where(flip_i, control, significant),
            np.where(flip_i, significant, control)))
    block_null = np.asarray(block_null)
    independent_null = np.asarray(independent_null)

    def one_sided(null: np.ndarray) -> float:
        return float((1.0 + np.sum(null >= observed)) / (1.0 + len(null)))

    return {
        "observed": observed,
        "n_pairs": int(significant.size),
        "n_blocks": int(len(codes)),
        "permutation_p_one_sided": one_sided(block_null),
        "null_mean": float(block_null.mean()),
        "null_2.5pct": float(np.percentile(block_null, 2.5)),
        "null_97.5pct": float(np.percentile(block_null, 97.5)),
        "permutation_p_independent_pairs": one_sided(independent_null),
        "null_sd_block_level": float(block_null.std(ddof=1)),
        "null_sd_independent_pairs": float(independent_null.std(ddof=1)),
        "draws": int(len(block_null)),
        "null_definition": "PRIMARY: one label flip per 1-Mb block, applied to "
                           "every matched pair in that block, so pairs sharing "
                           "a CpG or variant move together. The "
                           "independent-pairs p-value is anti-conservative and "
                           "is reported only for comparison.",
    }


def block_interval(frame: pd.DataFrame, statistic, draws: int,
                   rng: np.random.Generator,
                   block_column: str = "_block") -> tuple[float, float, int]:
    """Block bootstrap. `block_column` must be '_pair_block' for any paired
    statistic, so that a matched pair is resampled as one unit; '_block' is
    correct only for row-level statistics such as the pooled AUROC."""
    if frame.empty:
        return float("nan"), float("nan"), 0
    codes = frame[block_column].to_numpy()
    order = np.argsort(codes, kind="stable")
    sorted_codes = codes[order]
    boundaries = np.flatnonzero(np.r_[True, sorted_codes[1:] != sorted_codes[:-1]])
    groups = np.split(order, boundaries[1:])
    values = []
    for _ in range(draws):
        picks = rng.integers(0, len(groups), len(groups))
        rows = np.concatenate([groups[p] for p in picks])
        value = statistic(frame.take(rows))
        if np.isfinite(value):
            values.append(value)
    if not values:
        return float("nan"), float("nan"), len(groups)
    return (float(np.percentile(values, 2.5)),
            float(np.percentile(values, 97.5)), len(groups))


# --------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-root", type=Path, default=Path("."))
    p.add_argument("--scores-template",
                   default=("results/journal/ablation_breast_epithelium/"
                            "{cohort}_variant_scoring/heldout/{model}/seed{seed}/"
                            "pair_scores.csv"))
    p.add_argument("--cohorts", nargs="+", default=["genoa", "egtex"])
    p.add_argument("--models", nargs="+", default=["fusion", "sequence"])
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--island-manifest", type=Path,
                   default=Path("data/HM450.hg38.manifest.CpGIsland.tsv.gz"))
    p.add_argument("--observed-beta-csv", type=Path, default=None,
                   help="predictions.csv with probeID and true_beta, for the "
                        "observed baseline-methylation covariate.")
    p.add_argument("--sequence-composition-csv", type=Path, default=None,
                   help="probeID and gc_content; include once data/ is rebuilt.")
    p.add_argument("--extra-thresholds", nargs="*", type=float,
                   default=[1e-5, 1e-6, 5e-8])
    p.add_argument("--bootstrap-draws", type=int, default=500)
    p.add_argument("--permutation-draws", type=int, default=2000)
    p.add_argument("--random-seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path,
                   default=Path("results/journal/ablation_breast_epithelium/"
                                "matching_diagnostics"))
    return p.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    rng = np.random.default_rng(args.random_seed)

    island = load_island_manifest(args.island_manifest)
    if island is None:
        LOGGER.warning("CpG-island manifest not found at %s; cgi_position will "
                       "be unavailable", args.island_manifest)

    observed = None
    if args.observed_beta_csv and Path(args.observed_beta_csv).exists():
        frame = pd.read_csv(args.observed_beta_csv, usecols=["probeID", "true_beta"])
        observed = frame.rename(columns={"true_beta": "baseline_beta_observed"})
        observed = observed.drop_duplicates("probeID")
    composition = None
    if args.sequence_composition_csv and Path(args.sequence_composition_csv).exists():
        composition = pd.read_csv(args.sequence_composition_csv,
                                  usecols=["probeID", "gc_content"]
                                  ).drop_duplicates("probeID")

    numeric = ["distance_bp", "maf", "baseline_beta_predicted",
               "baseline_beta_observed", "gc_content"]
    categorical = ["substitution", "cgi_position"]

    # Matching schemes, each a superset of the previous one.
    schemes = {
        "distance_only": ["distance_bp"],
        "distance_maf": ["distance_bp", "maf"],
        "distance_maf_substitution": ["distance_bp", "maf", "substitution"],
        "distance_maf_substitution_cgi":
            ["distance_bp", "maf", "substitution", "cgi_position"],
        "full_with_predicted_beta":
            ["distance_bp", "maf", "substitution", "cgi_position",
             "baseline_beta_predicted"],
    }

    out_dir = args.output_dir
    balance_rows: list[dict] = []
    result_rows: list[dict] = []
    diagnostics: dict = {}
    availability: dict = {}

    for cohort in args.cohorts:
        significance = DEFAULT_SIGNIFICANCE[cohort]
        for model in args.models:
            frames = []
            for seed in args.seeds:
                path = args.results_root / args.scores_template.format(
                    cohort=cohort, model=model, seed=seed)
                if not path.exists():
                    raise SystemExit(f"missing pair scores: {path}")
                frames.append(pd.read_csv(path, low_memory=False))
            long = pd.concat(frames, ignore_index=True)
            ensemble = long.groupby("Pair_UID", as_index=False).agg(
                Predicted_Delta_M=("Predicted_Delta_M", "mean"),
                Predicted_Delta_Beta=("Predicted_Delta_Beta", "mean"),
                WT_Beta_RC_Avg=("WT_Beta_RC_Avg", "mean"),
                **{c: (c, "first") for c in
                   ("Ref", "Alt", "probeID", "cpg_chr", "cpg_pos_hg38",
                    "abs_distance_bp", "creates_cpg", "destroys_cpg")},
                **({"p_wald": ("p_wald", "first")} if "p_wald" in long
                   else {"pvalue": ("pvalue", "first")}),
                **({"af_genoa": ("af_genoa", "first")} if "af_genoa" in long
                   else {}),
                **({"maf": ("maf", "first")} if "maf" in long else {}),
            )
            data = assemble(ensemble, cohort, significance, island, observed,
                            composition)
            tag = f"{cohort}_{model}"
            availability[tag] = {
                column: int(data[column].notna().sum()) if column in data else 0
                for column in numeric
            }
            availability[tag]["pairs"] = int(len(data))
            availability[tag]["significant"] = int(data["significant"].sum())

            context = {"cohort": cohort, "model": model,
                       "significance_threshold": significance}
            balance_rows.extend(balance_table(data, "before_matching", numeric,
                                              categorical, scheme="", **context))

            for scheme, covariates in schemes.items():
                usable = [c for c in covariates
                          if c in EXACT_COVARIATES or data[c].notna().any()]
                if "distance_bp" not in usable:
                    continue
                # A fresh, deterministically seeded generator per
                # (cohort, model, scheme). Sharing one generator made the
                # matched set depend on how many draws earlier schemes had
                # consumed, so re-running the script moved the point estimates
                # (GENOA's fullest scheme shifted 0.588 -> 0.585 between runs).
                # The matched set must be reproducible for the reported
                # numbers to be checkable.
                # Seed per (cohort, scheme) so every model is evaluated on
                # the SAME matched pairs: none of distance, MAF, substitution
                # class or island position depends on the model, so letting the
                # draw order differ by model would make a fusion-versus-
                # sequence comparison partly a comparison of two different
                # control sets. Measured effect of the old seeding: identical
                # controls under distance-only, but only 96.7% shared under the
                # fullest scheme. The one exception is the scheme that matches
                # on the model's OWN predicted baseline methylation, which is
                # model-specific by construction.
                model_specific = "baseline_beta_predicted" in usable
                scheme_seed = stable_seed(args.random_seed, cohort, scheme,
                                          model if model_specific else "shared")
                matched, info = greedy_match(data, usable, DEFAULT_CALIPERS,
                                             np.random.default_rng(scheme_seed))
                if not matched.empty:
                    # A matched pair's two members sit at different CpGs and so
                    # almost always in different 1-Mb blocks: measured at 98.6%
                    # of GENOA pairs and 95.7% of eGTEx pairs. Resampling ROWS
                    # by block therefore draws one member without its partner
                    # and the pair is lost, which silently shrank and biased the
                    # within-pair bootstrap. The resampling unit for a paired
                    # statistic must be the PAIR, so both rows carry the block
                    # of the significant member and are resampled together.
                    significant_block = (matched[matched["significant"] == 1]
                                         .set_index("_match_id")["_block"])
                    matched["_pair_block"] = (matched["_match_id"]
                                              .map(significant_block)
                                              .fillna(matched["_block"]))
                diagnostics[f"{tag}::{scheme}"] = {**info, "covariates": usable,
                                                  "scheme_seed": int(scheme_seed)}
                if matched.empty:
                    LOGGER.warning("%s %s: no matched pairs", tag, scheme)
                    continue
                balance_rows.extend(balance_table(
                    matched, "after_matching", numeric, categorical,
                    scheme=scheme, **context))
                # Save the matched set so every statistic quoted from it can be
                # recomputed on exactly these rows.
                atomic_csv(matched[["Pair_UID", "_match_id", "significant",
                                    "_block", "_pair_block", "probeID",
                                    "distance_bp", "Predicted_Delta_M",
                                    "Predicted_Delta_Beta"]],
                           out_dir / "matched_sets" / f"{tag}__{scheme}.csv")

                for label, column in (("m", "Predicted_Delta_M"),
                                      ("beta", "Predicted_Delta_Beta")):
                    pooled = pooled_auroc(matched, column)
                    low, high, blocks = block_interval(
                        matched, lambda f, c=column: pooled_auroc(f, c),
                        args.bootstrap_draws, rng)
                    result_rows.append({
                        **context, "scheme": scheme, "scale": label,
                        "metric": "pooled_auroc", "value": pooled,
                        "ci_low": low, "ci_high": high, "n_blocks": blocks,
                        "matched_pairs": info["matched_pairs"],
                        "common_support_fraction": info["common_support_fraction"],
                    })
                    concordance = within_pair_concordance(matched, column)
                    low, high, blocks = block_interval(
                        matched, lambda f, c=column: within_pair_concordance(f, c),
                        args.bootstrap_draws, rng, block_column="_pair_block")
                    permutation = within_pair_permutation(
                        matched, column, args.permutation_draws, rng)
                    result_rows.append({
                        **context, "scheme": scheme, "scale": label,
                        "metric": "within_pair_concordance", "value": concordance,
                        "ci_low": low, "ci_high": high, "n_blocks": blocks,
                        "matched_pairs": info["matched_pairs"],
                        "common_support_fraction": info["common_support_fraction"],
                        "permutation_p_one_sided":
                            permutation.get("permutation_p_one_sided"),
                        "permutation_p_independent_pairs":
                            permutation.get("permutation_p_independent_pairs"),
                        "permutation_null_mean": permutation.get("null_mean"),
                        "permutation_n_blocks": permutation.get("n_blocks"),
                    })
                LOGGER.info("%s %s: %d matched pairs, common support %.2f",
                            tag, scheme, info["matched_pairs"],
                            info["common_support_fraction"])

            if model == "fusion":
                for threshold in args.extra_thresholds:
                    alternative = assemble(ensemble, cohort, threshold, island,
                                           observed, composition)
                    if alternative["significant"].sum() < 50:
                        continue
                    threshold_seed = stable_seed(args.random_seed, cohort,
                                                 model, threshold)
                    matched, info = greedy_match(
                        alternative, ["distance_bp"], DEFAULT_CALIPERS,
                        np.random.default_rng(threshold_seed))
                    if matched.empty:
                        continue
                    result_rows.append({
                        "cohort": cohort, "model": model,
                        "significance_threshold": threshold,
                        "scheme": "distance_only", "scale": "m",
                        "metric": "pooled_auroc_threshold_sensitivity",
                        "value": pooled_auroc(matched, "Predicted_Delta_M"),
                        "ci_low": np.nan, "ci_high": np.nan, "n_blocks": np.nan,
                        "matched_pairs": info["matched_pairs"],
                        "common_support_fraction": info["common_support_fraction"],
                    })

    out = out_dir
    atomic_csv(pd.DataFrame(balance_rows), out / "balance_diagnostics.csv")
    atomic_csv(pd.DataFrame(result_rows), out / "matched_discrimination.csv")
    atomic_json({
        "analysis": "matched-control diagnostics and extended matching",
        "reviewer_items": ["R2.4", "R3.5"],
        "schemes": schemes,
        "calipers": DEFAULT_CALIPERS,
        "exact_covariates": list(EXACT_COVARIATES),
        "matching_diagnostics": diagnostics,
        "covariate_availability": availability,
        "unavailable_covariates": {
            "gc_content": "needs reference sequence per pair; hg38 is not in "
                          "the cluster export. Supply "
                          "--sequence-composition-csv after rebuilding data/.",
            "ld_and_finemapping": "not present in the exported cohort "
                                  "statistics; the lead-mQTL subset is the "
                                  "closest available high-confidence set",
            "baseline_beta_observed": "TCGA breast cohort median, correct "
                                      "tissue for eGTEx breast but NOT for "
                                      "GENOA whole blood, and only for probes "
                                      "in our test split",
        },
        "caveats": [
            "matching on observed covariates cannot rule out confounding by "
            "unmeasured variables",
            "matching on the model's own predicted baseline beta partially "
            "conditions on the quantity being evaluated and is a sensitivity "
            "analysis only",
            "association significance is a proxy for a causal methylation "
            "effect",
            "precision and prevalence from a matched set do not transfer to "
            "the unmatched cohort",
        ],
    }, out / "matching_diagnostics_summary.json")
    LOGGER.info("wrote outputs to %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
