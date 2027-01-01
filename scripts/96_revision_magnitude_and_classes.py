#!/usr/bin/env python3
"""Revision reanalyses of already-scored external variant--CpG pairs.

Answers reviewer requests that need no new forward pass: every number here is
derived from the pair_scores.csv tables written by 20_variant_scoring.py.

  R1.M1b  magnitude rank correlations, |predicted| vs |measured|, on an
          explicitly named scale (beta and M reported side by side)
  R1.M1c  distance-matched discrimination reported both pooled and as
          within-pair concordance
  R1.M2b  the variant class that destroys a NEARBY CpG while leaving the
          target CpG intact -- the class the NCOA2 candidate belongs to and
          that the primary signed analyses exclude
  R2.3    resampling unit and the counts of independent variants, CpGs,
          genes and 1-Mb blocks behind every test
  R2.7    stratification by cohort, distance, measured effect size and
          CpG-altering class, fusion against sequence-only throughout
  R3.2    precision among top-ranked variants, against a distance-only
          ranker and a random ranker

Intervals resample whole 1-Mb blocks keyed on the CpG coordinate, matching
21_variant_evaluation.py, so a variant that sits across a block boundary from
its CpG still travels with that CpG.

Nothing here is biological validation: these are concordance measurements
between model output and published association statistics.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

LOGGER = logging.getLogger("revision_reanalysis")

BLOCK_BP = 1_000_000
SEEDS = (42, 43, 44)
MODELS = ("fusion", "sequence")

# Measured-effect and p-value columns differ by cohort; both are normalised to
# beta_ref_to_alt / pvalue by 20_variant_scoring.py, but fall back by cohort.
COHORT_COLUMNS = {
    "genoa": {"effect": "beta_genoa_ref_to_alt", "pvalue": "p_wald", "af": "af_genoa"},
    "egtex": {"effect": "beta_ref_to_alt", "pvalue": "pvalue", "af": None},
}
DEFAULT_SIGNIFICANCE = {"genoa": 5e-8, "egtex": 1.483e-5}


# --------------------------------------------------------------------------
# io helpers, matching the conventions of the existing scripts
# --------------------------------------------------------------------------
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
# metrics
# --------------------------------------------------------------------------
def safe_spearman(x: Sequence[float], y: Sequence[float]) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def safe_auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    labels = np.asarray(labels, dtype=float)
    scores = np.asarray(scores, dtype=float)
    keep = np.isfinite(labels) & np.isfinite(scores)
    labels, scores = labels[keep], scores[keep]
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def signed_spearman(frame: pd.DataFrame, scale: str) -> float:
    return safe_spearman(frame[f"Predicted_Delta_{scale}"], frame["_effect"])


def magnitude_spearman(frame: pd.DataFrame, scale: str) -> float:
    """R1.M1b. Rank correlation of |predicted| against |measured|."""
    return safe_spearman(frame[f"Predicted_Delta_{scale}"].abs(), frame["_effect"].abs())


def direction_agreement(frame: pd.DataFrame, scale: str) -> float:
    predicted = np.sign(frame[f"Predicted_Delta_{scale}"].to_numpy(float))
    measured = np.sign(frame["_effect"].to_numpy(float))
    keep = (predicted != 0) & (measured != 0)
    if not keep.any():
        return float("nan")
    return float(np.mean(predicted[keep] == measured[keep]))


def directional_auroc(frame: pd.DataFrame, scale: str) -> float:
    labels = (frame["_effect"].to_numpy(float) > 0).astype(int)
    return safe_auroc(labels, frame[f"Predicted_Delta_{scale}"].to_numpy(float))


def discrimination_auroc(frame: pd.DataFrame, scale: str) -> float:
    labels = frame["_significant"].to_numpy(int)
    return safe_auroc(labels, frame[f"Predicted_Delta_{scale}"].abs().to_numpy(float))


def distance_only_auroc(frame: pd.DataFrame, scale: str = "") -> float:
    labels = frame["_significant"].to_numpy(int)
    return safe_auroc(labels, -frame["abs_distance_bp"].to_numpy(float))


def block_groups(frame: pd.DataFrame) -> tuple[list[np.ndarray], int]:
    """Row indices per 1-Mb block.

    Built with one argsort rather than a flatnonzero scan per block: the scan
    is O(blocks x rows), which on 40k pairs in 2,800 blocks dominated
    everything else in this script.
    """
    codes = frame["_block"].to_numpy()
    order = np.argsort(codes, kind="stable")
    sorted_codes = codes[order]
    boundaries = np.flatnonzero(np.r_[True, sorted_codes[1:] != sorted_codes[:-1]])
    groups = np.split(order, boundaries[1:])
    return groups, len(groups)


def block_bootstrap(frame: pd.DataFrame, metric: Callable[[pd.DataFrame], float],
                    draws: int, rng: np.random.Generator) -> tuple[float, float, int]:
    """Percentile interval resampling whole blocks, not rows."""
    if frame.empty:
        return float("nan"), float("nan"), 0
    groups, n_blocks = block_groups(frame)
    values: list[float] = []
    for _ in range(draws):
        picks = rng.integers(0, n_blocks, n_blocks)
        rows = np.concatenate([groups[p] for p in picks])
        value = metric(frame.take(rows))
        if np.isfinite(value):
            values.append(value)
    if not values:
        return float("nan"), float("nan"), n_blocks
    return (float(np.percentile(values, 2.5)),
            float(np.percentile(values, 97.5)),
            n_blocks)


def counts(frame: pd.DataFrame) -> dict:
    """R2.3. The independent units behind a test."""
    out = {
        "pairs": int(len(frame)),
        "variants": int(frame["Variant_ID"].nunique()),
        "cpgs": int(frame["probeID"].nunique()),
        "blocks_1mb": int(frame["_block"].nunique()),
        "chromosomes": int(frame["cpg_chr"].nunique()),
    }
    if "Gene" in frame:
        out["genes"] = int(frame["Gene"].replace("", np.nan).dropna().nunique())
    return out


# Only these columns are read by the metrics, so the bootstrap carries no
# more than these. Copying 50 columns per draw was most of the runtime.
SLIM_COLUMNS = ("Predicted_Delta_Beta", "Predicted_Delta_M", "_effect",
                "_significant", "abs_distance_bp", "_block", "_match_id")


def slim(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[[c for c in SLIM_COLUMNS if c in frame.columns]]


def measure(frame: pd.DataFrame, metric: Callable[[pd.DataFrame], float], name: str,
            draws: int, rng: np.random.Generator, **context) -> dict:
    point = metric(frame)
    low, high, blocks = block_bootstrap(slim(frame), metric, draws, rng)
    row = dict(context)
    row.update({"metric": name, "value": point, "ci_low": low, "ci_high": high,
                "n_blocks": blocks})
    row.update(counts(frame))
    return row


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def load_cohort(root: Path, cohort: str, model: str, seeds: Iterable[int],
                template: str) -> pd.DataFrame:
    frames = []
    for seed in seeds:
        path = root / template.format(cohort=cohort, model=model, seed=seed)
        if not path.exists():
            raise FileNotFoundError(f"missing pair scores: {path}")
        frames.append(pd.read_csv(path, low_memory=False))
    long = pd.concat(frames, ignore_index=True)
    long["Seed"] = long["Seed"].astype(int)
    long["Model"] = model
    return long


def seed_ensemble(long: pd.DataFrame) -> pd.DataFrame:
    """Mean predicted effect across seeds, one row per pair.

    R1.m1 asks whether paired comparisons average the errors or the
    predictions. This averages the PREDICTIONS, which is what the manuscript's
    main signed analyses do; per-seed tests are reported alongside so the two
    are distinguishable.
    """
    static = [c for c in long.columns
              if c not in {"Seed", "Weights_Path", "Weights_SHA256", "Pair_UID"}
              and not c.startswith(("Predicted_", "Absolute_", "WT_", "MUT_", "Delta_"))]
    grouped = long.groupby("Pair_UID", sort=False)
    out = grouped[static].first().reset_index(drop=False)
    for column in ("Predicted_Delta_Beta", "Predicted_Delta_M"):
        out[column] = grouped[column].mean().to_numpy()
    out["Seed"] = -1
    return out


def annotate(frame: pd.DataFrame, cohort: str, significance: float) -> pd.DataFrame:
    columns = COHORT_COLUMNS[cohort]
    effect = columns["effect"]
    if effect not in frame:
        effect = "beta_ref_to_alt"
    pvalue = columns["pvalue"] if columns["pvalue"] in frame else "pvalue"
    frame = frame.copy()
    frame["_effect"] = pd.to_numeric(frame[effect], errors="coerce")
    frame["_pvalue"] = pd.to_numeric(frame[pvalue], errors="coerce")
    frame["_significant"] = (frame["_pvalue"] < significance).astype(int)
    frame["_block"] = (frame["cpg_chr"].astype(str) + ":"
                       + (frame["cpg_pos_hg38"] // BLOCK_BP).astype(int).astype(str))
    for column in ("alters_target_cpg", "creates_cpg", "destroys_cpg"):
        frame[column] = frame[column].astype(str).str.lower().isin({"true", "1", "yes"})
    frame["_cpg_altering"] = frame["creates_cpg"] | frame["destroys_cpg"]
    # The four classes a reviewer can ask about separately.
    frame["_cpg_class"] = np.select(
        [frame["alters_target_cpg"],
         frame["destroys_cpg"] & ~frame["alters_target_cpg"],
         frame["creates_cpg"] & ~frame["alters_target_cpg"]],
        ["alters_target_cpg", "destroys_nearby_cpg", "creates_nearby_cpg"],
        default="cpg_neutral")
    return frame


# --------------------------------------------------------------------------
# analyses
# --------------------------------------------------------------------------
def signed_block(frame: pd.DataFrame, draws: int, rng: np.random.Generator,
                 **context) -> list[dict]:
    """Signed and magnitude concordance on both scales, explicitly labelled."""
    rows = []
    for scale in ("Beta", "M"):
        for metric, name in (
            (signed_spearman, "signed_spearman"),
            (magnitude_spearman, "magnitude_spearman"),
            (direction_agreement, "direction_agreement"),
            (directional_auroc, "directional_auroc"),
        ):
            rows.append(measure(frame, lambda f, m=metric, s=scale: m(f, s),
                                f"{name}_{scale.lower()}_scale", draws, rng, **context))
    return rows


def within_pair_concordance(frame: pd.DataFrame, scale: str = "Beta") -> float:
    """R1.M1c. Matched-pair concordance, as distinct from a pooled AUROC.

    For each matched pair, the fraction of pairs where the significant member
    carries the larger predicted magnitude. Ties count as one half, so the
    null value is 0.5 exactly, as for AUROC -- but this is computed WITHIN
    pairs, not pooled across them.
    """
    if "_match_id" not in frame:
        return float("nan")
    # Vectorised rather than a groupby: this runs once per bootstrap draw, and
    # a per-group Python loop over several thousand matched pairs dominated
    # the whole script.
    match = frame["_match_id"].to_numpy()
    label = frame["_significant"].to_numpy(int)
    magnitude = frame[f"Predicted_Delta_{scale}"].abs().to_numpy(float)
    keep = np.isfinite(magnitude)
    match, label, magnitude = match[keep], label[keep], magnitude[keep]
    if match.size == 0:
        return float("nan")
    # Bootstrap draws repeat whole blocks, so one _match_id can appear more
    # than once; rank the duplicates apart so each copy is its own pair.
    order = np.lexsort((label, match))
    match, label, magnitude = match[order], label[order], magnitude[order]
    boundaries = np.flatnonzero(np.r_[True, match[1:] != match[:-1]])
    sizes = np.diff(np.r_[boundaries, match.size])
    # Keep only groups that are exactly one control followed by one
    # significant member, which lexsort has put in that order.
    usable = boundaries[(sizes % 2 == 0) & (sizes >= 2)]
    if usable.size == 0:
        return float("nan")
    control = magnitude[usable]
    significant = magnitude[usable + 1]
    valid = (label[usable] == 0) & (label[usable + 1] == 1)
    control, significant = control[valid], significant[valid]
    if control.size == 0:
        return float("nan")
    wins = np.where(significant > control, 1.0,
                    np.where(significant == control, 0.5, 0.0))
    return float(wins.mean())


def distance_match(frame: pd.DataFrame, tolerance: int, rng: np.random.Generator
                   ) -> pd.DataFrame:
    """Greedy 1:1 match of significant to control pairs on |variant-CpG| distance.

    Reproduces the manuscript's matching rule (within `tolerance` bp) and, in
    addition, records a _match_id so the same matched set supports both the
    pooled AUROC and the within-pair concordance R1.M1c asks for.
    """
    significant = frame[frame["_significant"] == 1]
    controls = frame[frame["_significant"] == 0].copy()
    if significant.empty or controls.empty:
        return frame.iloc[0:0].assign(_match_id=pd.Series(dtype=int))
    order = rng.permutation(len(significant))
    available = {}
    for index, distance in zip(controls.index, controls["abs_distance_bp"].astype(int)):
        available.setdefault(int(distance), []).append(index)
    chosen_significant, chosen_control = [], []
    for position in order:
        row = significant.iloc[int(position)]
        target = int(row["abs_distance_bp"])
        hit = None
        for offset in range(0, tolerance + 1):
            for candidate in (target - offset, target + offset):
                bucket = available.get(candidate)
                if bucket:
                    hit = bucket.pop()
                    break
            if hit is not None:
                break
        if hit is not None:
            chosen_significant.append(row.name)
            chosen_control.append(hit)
    matched = pd.concat([frame.loc[chosen_significant], frame.loc[chosen_control]])
    matched["_match_id"] = list(range(len(chosen_significant))) * 2
    return matched


def discrimination_block(frame: pd.DataFrame, draws: int, rng: np.random.Generator,
                         tolerance: int, **context) -> list[dict]:
    """Discrimination on BOTH scales.

    The published values (GENOA marginal 0.600, distance-matched 0.556) rank
    by |Predicted_Delta_M|, the M scale, which the submitted manuscript does
    not state -- the same omission reviewer 1 raised about the 0.505 figure.
    Both scales are reported here so the published number is reproducible and
    the scale is never implicit.
    """
    rows = [measure(frame, distance_only_auroc, "distance_only_auroc",
                    draws, rng, **context)]
    for scale in ("M", "Beta"):
        rows.append(measure(
            frame, lambda f, s=scale: discrimination_auroc(f, s),
            f"discrimination_auroc_{scale.lower()}_scale_pooled", draws, rng,
            **context))
    matched = distance_match(frame, tolerance, rng)
    if not matched.empty:
        for scale in ("M", "Beta"):
            rows.append(measure(
                matched, lambda f, s=scale: discrimination_auroc(f, s),
                f"discrimination_auroc_{scale.lower()}_scale_distance_matched_pooled",
                draws, rng, **context))
            rows.append(measure(
                matched, lambda f, s=scale: within_pair_concordance(f, s),
                f"discrimination_within_pair_concordance_{scale.lower()}_scale",
                draws, rng, **context))
        rows.append(measure(matched, distance_only_auroc,
                            "distance_only_auroc_distance_matched", draws, rng, **context))
    return rows


def precision_at_k(frame: pd.DataFrame, fractions: Sequence[float]) -> list[dict]:
    """R3.2. Precision among top-ranked variants, against two null rankers."""
    rows = []
    n = len(frame)
    base = float(frame["_significant"].mean()) if n else float("nan")
    rng = np.random.default_rng(0)
    rankers = {
        "fusion_abs_delta_beta": frame["Predicted_Delta_Beta"].abs().to_numpy(float),
        "distance_only": -frame["abs_distance_bp"].to_numpy(float),
        "random": rng.random(n),
    }
    labels = frame["_significant"].to_numpy(int)
    for name, score in rankers.items():
        order = np.argsort(-score, kind="stable")
        for fraction in fractions:
            k = max(1, int(round(fraction * n)))
            top = labels[order[:k]]
            rows.append({
                "ranker": name, "top_fraction": fraction, "k": k,
                "precision": float(top.mean()),
                "lift_over_base_rate": float(top.mean() / base) if base else np.nan,
                "base_rate": base, "n": n,
            })
    return rows


def stratify(frame: pd.DataFrame, draws: int, rng: np.random.Generator,
             **context) -> list[dict]:
    """R2.7. The same signed metrics inside each stratum."""
    rows = []
    distance_edges = [(0, 50), (50, 100), (100, 200), (200, 400), (400, 501)]
    for low, high in distance_edges:
        subset = frame[(frame["abs_distance_bp"] >= low)
                       & (frame["abs_distance_bp"] < high)]
        if len(subset) < 30:
            continue
        rows.extend(signed_block(subset, draws, rng,
                                 stratum="distance_bp", stratum_value=f"{low}-{high}",
                                 **context))
    magnitude = frame["_effect"].abs()
    if magnitude.notna().sum() > 100:
        quartiles = pd.qcut(magnitude, 4, labels=["q1", "q2", "q3", "q4"],
                            duplicates="drop")
        for level in quartiles.cat.categories:
            subset = frame[quartiles == level]
            if len(subset) < 30:
                continue
            rows.extend(signed_block(subset, draws, rng,
                                     stratum="measured_effect_quartile",
                                     stratum_value=str(level), **context))
    for level, subset in frame.groupby("_cpg_class", sort=True):
        if len(subset) < 30:
            continue
        rows.extend(signed_block(subset, draws, rng,
                                 stratum="cpg_class", stratum_value=str(level),
                                 **context))
    return rows


# --------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-root", type=Path, default=Path("."),
                   help="Directory that holds the results/ tree with pair scores.")
    p.add_argument("--scores-template",
                   default=("results/journal/ablation_breast_epithelium/"
                            "{cohort}_variant_scoring/heldout/{model}/seed{seed}/"
                            "pair_scores.csv"))
    p.add_argument("--cohorts", nargs="+", default=["genoa", "egtex"])
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--significance", type=float, default=None,
                   help="Override the per-cohort default threshold.")
    p.add_argument("--extra-thresholds", nargs="*", type=float,
                   default=[1e-5, 1e-6, 5e-8],
                   help="R2.4 threshold sensitivity for the discrimination tests.")
    p.add_argument("--distance-tolerance", type=int, default=10)
    p.add_argument("--bootstrap-draws", type=int, default=500)
    p.add_argument("--precision-fractions", nargs="+", type=float,
                   default=[0.01, 0.02, 0.05, 0.10, 0.25])
    p.add_argument("--random-seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path,
                   default=Path("results/journal/ablation_breast_epithelium/"
                                "revision_reanalysis"))
    return p.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    rng = np.random.default_rng(args.random_seed)
    draws = args.bootstrap_draws

    signed_rows: list[dict] = []
    discrimination_rows: list[dict] = []
    stratified_rows: list[dict] = []
    precision_rows: list[dict] = []
    inventory: dict = {}

    for cohort in args.cohorts:
        significance = (args.significance if args.significance is not None
                        else DEFAULT_SIGNIFICANCE[cohort])
        for model in args.models:
            long = load_cohort(args.results_root, cohort, model, args.seeds,
                               args.scores_template)
            ensemble = seed_ensemble(long)
            per_seed = {int(s): g for s, g in long.groupby("Seed", sort=True)}
            runs = {"seed_ensemble": ensemble}
            runs.update({f"seed{s}": g for s, g in per_seed.items()})

            for label, raw in runs.items():
                frame = annotate(raw, cohort, significance)
                context = {"cohort": cohort, "model": model, "run": label,
                           "significance_threshold": significance}

                # Primary signed set: significant, target CpG intact, no CpG
                # created or destroyed anywhere in the 3-mer. This is the
                # manuscript's primary filter, restated here explicitly.
                primary = frame[(frame["_significant"] == 1) & (~frame["_cpg_altering"])]
                signed_rows.extend(signed_block(primary, draws, rng,
                                                subset="primary_signed_significant",
                                                **context))

                # R1.M2b. The NCOA2 class: a nearby CpG is destroyed, the
                # target CpG survives. Excluded from the primary filter above.
                nearby = frame[(frame["_significant"] == 1)
                               & (frame["_cpg_class"] == "destroys_nearby_cpg")]
                if len(nearby) >= 30:
                    signed_rows.extend(signed_block(
                        nearby, draws, rng,
                        subset="significant_destroys_nearby_cpg_target_intact",
                        **context))
                # and the target-altering class, for contrast
                target = frame[(frame["_significant"] == 1)
                               & (frame["_cpg_class"] == "alters_target_cpg")]
                if len(target) >= 30:
                    signed_rows.extend(signed_block(
                        target, draws, rng,
                        subset="significant_alters_target_cpg", **context))

                if label == "seed_ensemble":
                    discrimination_set = frame[~frame["_cpg_altering"]]
                    discrimination_rows.extend(discrimination_block(
                        discrimination_set, draws, rng, args.distance_tolerance,
                        subset="cpg_neutral_all_pairs", **context))
                    for threshold in args.extra_thresholds:
                        alternative = annotate(raw, cohort, threshold)
                        alternative = alternative[~alternative["_cpg_altering"]]
                        if alternative["_significant"].sum() < 30:
                            continue
                        rows = discrimination_block(
                            alternative, draws, rng, args.distance_tolerance,
                            subset="cpg_neutral_all_pairs",
                            **{**context, "significance_threshold": threshold})
                        discrimination_rows.extend(rows)
                    stratified_rows.extend(stratify(
                        frame[frame["_significant"] == 1], draws, rng,
                        subset="significant", **context))
                    for row in precision_at_k(discrimination_set,
                                              args.precision_fractions):
                        row.update(context)
                        precision_rows.append(row)
                    inventory[f"{cohort}_{model}"] = {
                        "all_scored_pairs": counts(frame),
                        "cpg_neutral_pairs": counts(frame[~frame["_cpg_altering"]]),
                        "significant_cpg_neutral": counts(primary),
                        "by_cpg_class": {
                            str(k): counts(v) for k, v in frame.groupby("_cpg_class")
                        },
                    }
                    LOGGER.info("%s/%s: %s", cohort, model, inventory[f"{cohort}_{model}"]
                                ["significant_cpg_neutral"])

    out = args.output_dir
    atomic_csv(pd.DataFrame(signed_rows), out / "signed_concordance_by_class.csv")
    atomic_csv(pd.DataFrame(discrimination_rows), out / "discrimination_and_matching.csv")
    atomic_csv(pd.DataFrame(stratified_rows), out / "stratified_signed_concordance.csv")
    atomic_csv(pd.DataFrame(precision_rows), out / "precision_at_top_ranks.csv")
    atomic_json({
        "analysis": "revision reanalyses of scored external pairs",
        "reviewer_items": ["R1.M1b", "R1.M1c", "R1.M2b", "R2.3", "R2.7", "R3.2"],
        "bootstrap": {
            "unit": "1-Mb block keyed on the CpG coordinate "
                    "(cpg_chr, cpg_pos_hg38 // 1e6); a variant across a block "
                    "boundary from its CpG travels with the CpG",
            "draws": draws,
        },
        "seed_handling": "seed_ensemble averages the predicted effects across "
                         "seeds; per-seed rows are reported alongside",
        "scales": "every concordance metric is reported on both the beta and "
                  "the M scale, named in the metric column",
        "inventory": inventory,
        "interpretation": "concordance with published association statistics, "
                          "not experimental validation",
    }, out / "revision_reanalysis_summary.json")
    LOGGER.info("wrote outputs to %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
