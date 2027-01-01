#!/usr/bin/env python3
"""Tumour carriers of the prioritized candidates (R3.6, part of R2.6).

Reviewer 3 asks what the methylation looks like in the tumours that actually
carry each prioritized variant. The candidate table already names them:
`GDC_Case_Submitter_IDs` lists the TCGA participants carrying each somatic
variant, and `GDC_Occurrence_Count` gives how many.

READ THIS BEFORE READING ANY OUTPUT.

The carrier counts decide what this analysis can be. In the shipped candidate
table of 20 variants, 16 are carried by exactly ONE participant, one by two,
one by three and two by five. The prioritized NCOA2 variant has a single
carrier. At those counts there is no carrier-versus-non-carrier comparison to
make: a one-sample "group" has no variance, a rank among ~780 tumours is a
descriptive statistic and not a test, and any p-value computed from it would
be a statement about the non-carrier distribution rather than about the
variant. This script therefore reports position within the non-carrier
distribution and REFUSES to emit a hypothesis test below
--min-carriers-for-test (default 10). That is not a limitation of the code; it
is the finding, and the honest response to R3.6 is to state it.

What is reported per candidate:
  carrier beta at the candidate's own probe, per carrier sample
  the non-carrier distribution at the same probe (n, median, IQR, SD)
  the carrier's percentile and robust z within that distribution
  whether the observed direction matches the model's predicted direction

The last line is the only one that speaks to the prediction, and even then it
is one draw: with a single carrier, agreement is a coin flip 50% of the time.

Somatic variants in tumours are additionally confounded in ways germline mQTL
analysis is not: tumour purity, copy number at the locus, and the fact that a
somatic variant and a methylation change may both be downstream of the same
process rather than one causing the other. None of that is adjusted here.

NOTE ON INPUT FORMAT. data/build_tcga_tumor_cohort.py writes AGGREGATED
columns (Median_Beta, M_Value_Target, Binary_State_Target,
n_samples_observed), not one column per tumour barcode. Given that file this
script therefore reports carrier counts and logs that per-carrier beta is
unavailable; it does not fail. Per-carrier values would require reading the
raw TCGA-BRCA.methylation450.tsv.gz, whose columns are barcodes, in chunks.
That is deliberately not implemented: with a single carrier for most
candidates it would add no inference, only the appearance of one.

Input: the tumour cohort written by data/build_tcga_tumor_cohort.py, which
draws the ~780 primary-tumour columns from the SAME
TCGA-BRCA.methylation450.tsv.gz that build_data.sh already downloads. Prefer
tcga_tumor_unpaired.csv where a carrier is absent from the training normals,
since a carrier who also contributed a training normal is not independent of
the model.
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger("tumour_carriers")

PARTICIPANT_RE = re.compile(r"^(TCGA[-.][A-Z0-9]{2}[-.][A-Z0-9]{4})", re.IGNORECASE)


def participant_of(barcode: str) -> str | None:
    match = PARTICIPANT_RE.match(str(barcode))
    return match.group(1).upper().replace(".", "-") if match else None


def parse_case_ids(value) -> list[str]:
    """The column is a JSON-ish list written by the candidate builder."""
    if pd.isna(value):
        return []
    text = str(value).strip()
    if not text or text in {"[]", "nan"}:
        return []
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        parsed = [p.strip().strip('"\'') for p in text.strip("[]").split(",")]
    if isinstance(parsed, str):
        parsed = [parsed]
    return [str(p).strip().upper() for p in parsed if str(p).strip()]


def atomic_write(obj, path: Path, is_frame: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    if is_frame:
        obj.to_csv(temporary, index=False)
    else:
        with temporary.open("w") as handle:
            json.dump(obj, handle, indent=2, sort_keys=True, default=str)
            handle.write("\n")
    os.replace(temporary, path)


def robust_z(value: float, reference: np.ndarray) -> float:
    median = float(np.median(reference))
    mad = float(np.median(np.abs(reference - median)))
    if mad < 1e-12:
        return float("nan")
    return (value - median) / (1.4826 * mad)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--candidates", type=Path,
                   default=Path("results/journal/ablation_breast_epithelium/"
                                "candidates/top_candidates.csv"))
    p.add_argument("--tumour-cohort", type=Path,
                   default=Path("data/external/tcga_tumor/tcga_tumor_all.csv"),
                   help="from data/build_tcga_tumor_cohort.py. Prefer "
                        "tcga_tumor_unpaired.csv when carriers also appear in "
                        "the training normals.")
    p.add_argument("--beta-column", default="Median_Beta",
                   help="per-sample beta column name in the tumour cohort; if "
                        "the cohort is wide (one column per barcode) this is "
                        "ignored and barcode columns are detected.")
    p.add_argument("--min-carriers-for-test", type=int, default=10,
                   help="below this, no hypothesis test is emitted. Default 10.")
    p.add_argument("--output-dir", type=Path,
                   default=Path("results/journal/ablation_breast_epithelium/"
                                "candidates/tumour_carriers"))
    return p.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    candidates = pd.read_csv(args.candidates, low_memory=False)
    for column in ("probeID", "GDC_Case_Submitter_IDs"):
        if column not in candidates.columns:
            raise SystemExit(f"{args.candidates} lacks required column {column}")
    candidates["_carriers"] = candidates["GDC_Case_Submitter_IDs"].map(parse_case_ids)
    candidates["_n_carriers"] = candidates["_carriers"].map(len)

    counts = candidates["_n_carriers"].value_counts().sort_index()
    LOGGER.info("carrier counts across %d candidates: %s",
                len(candidates), dict(counts))
    if candidates["_n_carriers"].max() < args.min_carriers_for_test:
        LOGGER.warning(
            "NO candidate reaches %d carriers (maximum is %d). This analysis "
            "is descriptive only; no hypothesis test will be emitted, and the "
            "absence of one is the answer to the reviewer's question, not a "
            "gap in it.", args.min_carriers_for_test,
            int(candidates["_n_carriers"].max()))

    if not args.tumour_cohort.exists():
        # The counts alone already determine what is possible, so report them
        # rather than failing: this is the part that needs no tumour matrix.
        atomic_write({
            "analysis": "tumour carriers of prioritized candidates",
            "reviewer_items": ["R3.6"],
            "tumour_cohort_present": False,
            "tumour_cohort_expected_at": str(args.tumour_cohort),
            "n_candidates": int(len(candidates)),
            "carrier_count_distribution": {str(k): int(v) for k, v in counts.items()},
            "max_carriers": int(candidates["_n_carriers"].max()),
            "conclusion": (
                "Carrier counts are known from the candidate table alone and "
                "do not require the tumour methylation matrix. At these counts "
                "no carrier-versus-non-carrier test is available; the analysis "
                "can only be descriptive. Build the tumour cohort with "
                "data/build_tcga_tumor_cohort.py to add per-carrier beta "
                "values, but the inferential limit will not change."),
        }, args.output_dir / "carrier_counts_summary.json", False)
        atomic_write(
            candidates[["Candidate_ID", "Selected_Gene_Name", "probeID",
                        "Predicted_Delta_Beta", "_n_carriers"]]
            .rename(columns={"_n_carriers": "n_carriers"}),
            args.output_dir / "carrier_counts.csv", True)
        LOGGER.info("tumour cohort absent; wrote carrier counts only to %s",
                    args.output_dir)
        return 0

    tumours = pd.read_csv(args.tumour_cohort, low_memory=False)
    barcode_columns = [c for c in tumours.columns if participant_of(c)]
    rows = []

    if barcode_columns:                       # wide: one column per barcode
        indexed = tumours.set_index("probeID")
        participants = {c: participant_of(c) for c in barcode_columns}
        for _, candidate in candidates.iterrows():
            probe = str(candidate["probeID"])
            if probe not in indexed.index:
                continue
            series = pd.to_numeric(indexed.loc[probe, barcode_columns],
                                   errors="coerce")
            carriers = set(candidate["_carriers"])
            is_carrier = np.array([participants[c] in carriers
                                   for c in barcode_columns])
            carrier_values = series.to_numpy(float)[is_carrier]
            other = series.to_numpy(float)[~is_carrier]
            other = other[np.isfinite(other)]
            for barcode, value in zip(np.array(barcode_columns)[is_carrier],
                                      carrier_values):
                if not np.isfinite(value) or other.size < 20:
                    continue
                rows.append({
                    "Candidate_ID": candidate["Candidate_ID"],
                    "gene": candidate.get("Selected_Gene_Name"),
                    "probeID": probe,
                    "carrier_barcode": barcode,
                    "carrier_beta": float(value),
                    "n_carriers": int(candidate["_n_carriers"]),
                    "n_non_carriers": int(other.size),
                    "non_carrier_median": float(np.median(other)),
                    "non_carrier_iqr": float(np.percentile(other, 75)
                                             - np.percentile(other, 25)),
                    "carrier_percentile": float((other < value).mean() * 100.0),
                    "carrier_robust_z": robust_z(float(value), other),
                    "predicted_delta_beta": candidate.get("Predicted_Delta_Beta"),
                    "direction_matches_prediction": bool(
                        np.sign(value - np.median(other))
                        == np.sign(candidate.get("Predicted_Delta_Beta", 0.0))),
                    "hypothesis_test": "not computed; see summary",
                })
    else:
        LOGGER.warning("no per-barcode columns found in %s; the cohort appears "
                       "to be long-format. Per-carrier beta needs the wide "
                       "matrix or a sample column; writing counts only.",
                       args.tumour_cohort)

    if rows:
        frame = pd.DataFrame(rows)
        atomic_write(frame, args.output_dir / "carrier_methylation.csv", True)
        matched = int(frame["direction_matches_prediction"].sum())
        LOGGER.info("%d carrier observations; direction matched prediction in "
                    "%d of them", len(frame), matched)
    else:
        frame = pd.DataFrame()

    atomic_write({
        "analysis": "tumour carriers of prioritized candidates",
        "reviewer_items": ["R3.6"],
        "tumour_cohort_present": True,
        "tumour_cohort": str(args.tumour_cohort),
        "n_candidates": int(len(candidates)),
        "carrier_count_distribution": {str(k): int(v) for k, v in counts.items()},
        "max_carriers": int(candidates["_n_carriers"].max()),
        "carrier_observations": int(len(frame)),
        "direction_matched": (int(frame["direction_matches_prediction"].sum())
                              if len(frame) else 0),
        "hypothesis_test_emitted": False,
        "why_no_test": (
            f"no candidate reaches {args.min_carriers_for_test} carriers; a "
            "one- or few-sample group has no usable variance and a rank among "
            "non-carriers is descriptive, not inferential"),
        "caveats": [
            "with a single carrier, agreement between observed and predicted "
            "direction is a coin flip half the time and is not evidence",
            "tumour purity and copy number at the locus are not adjusted for",
            "a somatic variant and a methylation change may both be downstream "
            "of the same process; co-occurrence is not causation",
            "carriers who also contributed a training normal are not "
            "independent of the model; use tcga_tumor_unpaired.csv to exclude "
            "them",
        ],
    }, args.output_dir / "carrier_methylation_summary.json", False)
    LOGGER.info("wrote %s", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
