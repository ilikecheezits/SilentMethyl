#!/usr/bin/env python3
"""Order sensitivity of the gate decomposition (R1.M3, R2.5, R3.4).

The decomposition in the manuscript replaces three things in a fixed order:
the sequence representation d, the sequence gate g_d, then the context gate
g_c. Reviewers note, correctly, that the interaction term d(g_d) x d(d) is
assigned to whichever of the two moves second, so the split is path dependent
even though the three components always sum to the same total.

This script recomputes the decomposition along every one of the 3! = 6 paths
and reports, for each:

  * the variance of each component as a share of total predicted-effect
    variance,
  * the variance of the COMBINED gate contribution (sequence gate plus
    context gate) as a share of the total -- the quantity the manuscript
    reports as 18.7% in GENOA and 19.5% in eGTEx,
  * the partial rank correlation between the combined gate contribution and
    the measured effect, controlling for the sequence component.

It also reports the order-independent Shapley attribution: the average of a
piece's marginal contribution over all orders. That is the defensible summary
when no single order is privileged, and it is what we recommend quoting
rather than any one path.

Input is instrumented_pairs.csv from 54_gate_decomposition.py. The full
six-order table needs the eight M_V<d><gd><gc> vertex columns that script
writes; older tables carry only five vertices, and this script then reports
the two orders those support and says which are missing, rather than failing.

Vertex codes are three binary digits, d / g_d / g_c, 1 meaning that piece has
been moved from its REF to its ALT value.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from itertools import permutations
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata as stats_rankdata, spearmanr

LOGGER = logging.getLogger("gate_order")

PIECES = ("d", "g_d", "g_c")
PIECE_INDEX = {"d": 0, "g_d": 1, "g_c": 2}
BLOCK_BP = 1_000_000

# Vertices the older five-vertex tables already carry, under their legacy names.
LEGACY_VERTEX_COLUMNS = {
    "000": "M_REF_{p}",
    "100": "M_ALT_GateFrozenREF_{p}",
    "110": "M_ALT_GateEpiREF_{p}",
    "011": "M_REF_GateALT_{p}",
    "111": "M_ALT_{p}",
}

COHORT_EFFECT = {"genoa": "beta_genoa_ref_to_alt", "egtex": "beta_ref_to_alt"}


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


def vertex_code(moved: Sequence[str]) -> str:
    digits = ["0", "0", "0"]
    for piece in moved:
        digits[PIECE_INDEX[piece]] = "1"
    return "".join(digits)


ALL_CODES = ("000", "100", "010", "001", "110", "101", "011", "111")


def _strand_vertices(frame: pd.DataFrame, strand: str) -> dict[str, np.ndarray]:
    """Vertices for one strand, preferring the new names over the legacy ones."""
    out: dict[str, np.ndarray] = {}
    for code in ALL_CODES:
        new = f"M_V{code}_{strand}"
        if new in frame:
            out[code] = frame[new].to_numpy(float)
            continue
        legacy = LEGACY_VERTEX_COLUMNS.get(code)
        if legacy:
            name = legacy.format(p=strand)
            if name in frame:
                out[code] = frame[name].to_numpy(float)
    return out


def available_vertices(frame: pd.DataFrame, suffix: str) -> dict[str, np.ndarray]:
    """Vertex values on the requested strand view.

    RC_Avg is the manuscript's view. New tables carry it directly; legacy
    tables store each vertex per strand only, so average the two strands here
    -- the same averaging the scoring code applies to the predicted effect.
    """
    if suffix != "RC_Avg":
        return _strand_vertices(frame, suffix)
    direct = {code: frame[f"M_V{code}_RC_Avg"].to_numpy(float)
              for code in ALL_CODES if f"M_V{code}_RC_Avg" in frame}
    forward = _strand_vertices(frame, "FWD")
    reverse = _strand_vertices(frame, "RC")
    for code in ALL_CODES:
        if code in direct:
            continue
        if code in forward and code in reverse:
            direct[code] = (forward[code] + reverse[code]) / 2.0
    return direct


def partial_spearman(x: np.ndarray, y: np.ndarray, control: np.ndarray) -> float:
    """Rank partial correlation of x and y given control.

    Deliberately identical to the estimator in 54_gate_decomposition.py, which
    produced the published 0.0152 (GENOA) and 0.0091 (eGTEx): rank all three
    vectors, regress x and y on the control ranks, then take the PEARSON
    correlation of the two residual vectors. Re-ranking the residuals and
    applying Spearman a second time is a different estimator and gives a
    different number (0.0145 on GENOA), so it must not be substituted here --
    the whole point of this script is that its order-A row reproduces the
    published value.
    """
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(control)
    if finite.sum() < 10:
        return float("nan")
    xr = stats_rankdata(x[finite])
    yr = stats_rankdata(y[finite])
    cr = stats_rankdata(control[finite])

    def residual(target: np.ndarray) -> np.ndarray:
        design = np.column_stack([cr, np.ones_like(cr)])
        coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
        return target - design @ coefficients

    rx, ry = residual(xr), residual(yr)
    if np.ptp(rx) == 0 or np.ptp(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def block_interval(values: np.ndarray, blocks: np.ndarray, statistic,
                   draws: int, rng: np.random.Generator) -> tuple[float, float]:
    codes, inverse = np.unique(blocks, return_inverse=True)
    groups = [np.flatnonzero(inverse == i) for i in range(len(codes))]
    draws_out = []
    for _ in range(draws):
        picks = rng.integers(0, len(groups), len(groups))
        rows = np.concatenate([groups[p] for p in picks])
        value = statistic(rows)
        if np.isfinite(value):
            draws_out.append(value)
    if not draws_out:
        return float("nan"), float("nan")
    return (float(np.percentile(draws_out, 2.5)),
            float(np.percentile(draws_out, 97.5)))


def analyse_order(order: tuple[str, ...], vertices: dict[str, np.ndarray],
                  effect: np.ndarray, blocks: np.ndarray, draws: int,
                  rng: np.random.Generator) -> dict | None:
    """Components along one path, or None if the path needs a missing vertex."""
    path = ["000"]
    moved: list[str] = []
    for piece in order:
        moved.append(piece)
        path.append(vertex_code(moved))
    if any(code not in vertices for code in path):
        return None
    components = {}
    for index, piece in enumerate(order):
        components[piece] = vertices[path[index + 1]] - vertices[path[index]]
    total = vertices["111"] - vertices["000"]
    total_variance = float(np.var(total))
    combined_gate = components["g_d"] + components["g_c"]
    row = {
        "order": "->".join(order),
        "n_pairs": int(len(total)),
        "total_variance": total_variance,
        "reconstruction_max_abs_error": float(
            np.max(np.abs(sum(components.values()) - total))),
    }
    for piece, values in components.items():
        row[f"variance_share_{piece}"] = (float(np.var(values)) / total_variance
                                          if total_variance else np.nan)
    row["variance_share_combined_gate"] = (float(np.var(combined_gate)) / total_variance
                                           if total_variance else np.nan)
    sequence_component = components["d"]
    row["partial_spearman_combined_gate_given_sequence"] = partial_spearman(
        combined_gate, effect, sequence_component)
    row["spearman_sequence_component_vs_measured"] = float(
        spearmanr(sequence_component, effect).statistic)
    row["spearman_total_vs_measured"] = float(spearmanr(total, effect).statistic)

    def share(rows: np.ndarray) -> float:
        variance = float(np.var(total[rows]))
        return float(np.var(combined_gate[rows])) / variance if variance else np.nan

    low, high = block_interval(combined_gate, blocks, share, draws, rng)
    row["variance_share_combined_gate_ci_low"] = low
    row["variance_share_combined_gate_ci_high"] = high
    return row


def analyse_two_way(vertices: dict[str, np.ndarray], effect: np.ndarray,
                    blocks: np.ndarray, draws: int,
                    rng: np.random.Generator) -> list[dict]:
    """Sequence against COMBINED gate, under both possible orders.

    This is the reviewer's question in its smallest form, and it needs only
    the five vertices the original instrument already wrote, so it is
    answerable without re-running the forward pass:

      sequence_first  000 -> 100 -> 111   gates move against the ALT sequence
      gates_first     000 -> 011 -> 111   gates move against the REF sequence

    The interaction between a moved sequence and moved gates is charged to
    whichever moves second, so comparing the two bounds how much of the
    reported gate share is interaction rather than gate movement proper.
    """
    rows: list[dict] = []
    total = vertices["111"] - vertices["000"]
    total_variance = float(np.var(total))
    paths = {}
    if "100" in vertices:
        paths["sequence_first"] = (vertices["100"] - vertices["000"],
                                   vertices["111"] - vertices["100"])
    if "011" in vertices:
        paths["gates_first"] = (vertices["111"] - vertices["011"],
                                vertices["011"] - vertices["000"])
    for name, (sequence_component, gate_component) in paths.items():
        def share(rows_index: np.ndarray, gate=gate_component) -> float:
            variance = float(np.var(total[rows_index]))
            return float(np.var(gate[rows_index])) / variance if variance else np.nan
        low, high = block_interval(gate_component, blocks, share, draws, rng)
        rows.append({
            "split": name,
            "n_pairs": int(len(total)),
            "variance_share_sequence": (float(np.var(sequence_component))
                                        / total_variance if total_variance else np.nan),
            "variance_share_combined_gate": (float(np.var(gate_component))
                                             / total_variance
                                             if total_variance else np.nan),
            "variance_share_combined_gate_ci_low": low,
            "variance_share_combined_gate_ci_high": high,
            "partial_spearman_combined_gate_given_sequence": partial_spearman(
                gate_component, effect, sequence_component),
            "reconstruction_max_abs_error": float(
                np.max(np.abs(sequence_component + gate_component - total))),
        })
    return rows


def shapley(vertices: dict[str, np.ndarray]) -> dict | None:
    """Order-independent attribution: marginal contribution averaged over orders."""
    if len(vertices) < 8:
        return None
    totals = {piece: np.zeros_like(vertices["000"]) for piece in PIECES}
    orders = list(permutations(PIECES))
    for order in orders:
        moved: list[str] = []
        previous = "000"
        for piece in order:
            moved.append(piece)
            code = vertex_code(moved)
            totals[piece] = totals[piece] + (vertices[code] - vertices[previous])
            previous = code
    total = vertices["111"] - vertices["000"]
    total_variance = float(np.var(total))
    out = {"n_orders": len(orders)}
    combined = np.zeros_like(total)
    for piece in PIECES:
        values = totals[piece] / len(orders)
        out[f"shapley_variance_share_{piece}"] = (float(np.var(values)) / total_variance
                                                  if total_variance else np.nan)
        out[f"shapley_mean_abs_{piece}"] = float(np.mean(np.abs(values)))
        if piece != "d":
            combined = combined + values
    out["shapley_variance_share_combined_gate"] = (float(np.var(combined))
                                                   / total_variance
                                                   if total_variance else np.nan)
    out["reconstruction_max_abs_error"] = float(np.max(np.abs(
        sum(totals[p] / len(orders) for p in PIECES) - total)))
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--instrumented", nargs="+", required=True,
                   metavar="COHORT=PATH",
                   help="e.g. genoa=results/.../gate_decomposition/genoa/seed42/"
                        "instrumented_pairs.csv")
    p.add_argument("--suffix", default="RC_Avg",
                   choices=("RC_Avg", "FWD", "RC"),
                   help="Strand view; RC_Avg matches the manuscript.")
    p.add_argument("--block-key", choices=("variant", "cpg"), default="variant",
                   help="Coordinate the 1-Mb bootstrap blocks are keyed on. "
                        "'variant' reproduces the published gate intervals; "
                        "'cpg' matches the external-cohort evaluation.")
    p.add_argument("--bootstrap-draws", type=int, default=500)
    p.add_argument("--random-seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path,
                   default=Path("results/journal/ablation_breast_epithelium/"
                                "gate_decomposition/order_permutation"))
    return p.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    rng = np.random.default_rng(args.random_seed)

    rows: list[dict] = []
    two_way_rows: list[dict] = []
    shapley_rows: list[dict] = []
    coverage: dict = {}

    for specification in args.instrumented:
        if "=" not in specification:
            raise SystemExit(f"expected COHORT=PATH, got {specification!r}")
        cohort, raw_path = str(specification).split("=", 1)
        path = Path(raw_path)
        frame = pd.read_csv(path, low_memory=False)
        vertices = available_vertices(frame, args.suffix)
        effect_column = COHORT_EFFECT.get(cohort, "beta_ref_to_alt")
        if effect_column not in frame:
            raise SystemExit(f"{path} has no measured-effect column {effect_column}")
        effect = pd.to_numeric(frame[effect_column], errors="coerce").to_numpy(float)
        # The published gate analysis (54_gate_decomposition.py) keys blocks on
        # the VARIANT coordinate, while the external-cohort evaluation
        # (21_variant_evaluation.py) keys them on the CpG coordinate. They are
        # not interchangeable, and reproducing the published intervals
        # requires the variant key, so it is the default here. The CpG key is
        # available for comparison; within a 1-Mb block the two rarely differ,
        # but "rarely" is not "never" and the choice is now explicit.
        if args.block_key == "variant":
            blocks = (frame["chr"].astype(str) + ":"
                      + (frame["Position_1based"] // BLOCK_BP).astype(int).astype(str)
                      ).to_numpy()
        else:
            blocks = (frame["cpg_chr"].astype(str) + ":"
                      + (frame["cpg_pos_hg38"] // BLOCK_BP).astype(int).astype(str)
                      ).to_numpy()

        keep = np.isfinite(effect)
        for code in vertices:
            keep &= np.isfinite(vertices[code])
        vertices = {k: v[keep] for k, v in vertices.items()}
        effect, blocks = effect[keep], blocks[keep]

        missing = [c for c in ("000", "100", "010", "001", "110", "101", "011", "111")
                   if c not in vertices]
        coverage[cohort] = {
            "path": str(path), "pairs": int(keep.sum()),
            "vertices_present": sorted(vertices), "vertices_missing": missing,
        }
        LOGGER.info("%s: %d pairs, %d/8 vertices (missing %s)",
                    cohort, keep.sum(), len(vertices), missing or "none")

        computed = 0
        for order in permutations(PIECES):
            row = analyse_order(order, vertices, effect, blocks,
                                args.bootstrap_draws, rng)
            if row is None:
                continue
            row["cohort"] = cohort
            row["instrumented_file"] = str(path)
            rows.append(row)
            computed += 1
        coverage[cohort]["orders_computed"] = computed
        coverage[cohort]["orders_total"] = 6

        for row in analyse_two_way(vertices, effect, blocks,
                                   args.bootstrap_draws, rng):
            row["cohort"] = cohort
            two_way_rows.append(row)

        summary = shapley(vertices)
        if summary:
            summary["cohort"] = cohort
            shapley_rows.append(summary)

    if not rows and not two_way_rows:
        raise SystemExit("no order was computable from the supplied tables")

    if two_way_rows:
        atomic_csv(pd.DataFrame(two_way_rows),
                   args.output_dir / "two_way_sequence_vs_gate.csv")
    if not rows:
        atomic_json({
            "analysis": "order sensitivity of the gate decomposition",
            "reviewer_items": ["R1.M3", "R2.5", "R3.4"],
            "coverage": coverage,
            "note": ("Only the two-way sequence-against-gate split was "
                     "computable: this table predates the eight-vertex "
                     "instrument, so the three-way orders need 54_gate_"
                     "decomposition.py instrument re-run."),
        }, args.output_dir / "order_permutation_summary.json")
        LOGGER.warning("two-way split only; re-run the instrument for all six orders")
        return 0

    table = pd.DataFrame(rows)
    leading = ["cohort", "order", "n_pairs", "variance_share_d",
               "variance_share_g_d", "variance_share_g_c",
               "variance_share_combined_gate",
               "variance_share_combined_gate_ci_low",
               "variance_share_combined_gate_ci_high",
               "partial_spearman_combined_gate_given_sequence"]
    table = table[[c for c in leading if c in table]
                  + [c for c in table.columns if c not in leading]]
    atomic_csv(table, args.output_dir / "order_permutation_components.csv")
    if shapley_rows:
        atomic_csv(pd.DataFrame(shapley_rows),
                   args.output_dir / "shapley_attribution.csv")

    spread = {}
    for cohort, group in table.groupby("cohort"):
        spread[cohort] = {
            "orders_computed": int(len(group)),
            "combined_gate_share_min": float(group["variance_share_combined_gate"].min()),
            "combined_gate_share_max": float(group["variance_share_combined_gate"].max()),
            "combined_gate_share_mean": float(group["variance_share_combined_gate"].mean()),
            "sequence_gate_above_context_gate_in_all_orders": bool(
                (group["variance_share_g_d"] > group["variance_share_g_c"]).all()),
            "partial_spearman_min": float(
                group["partial_spearman_combined_gate_given_sequence"].min()),
            "partial_spearman_max": float(
                group["partial_spearman_combined_gate_given_sequence"].max()),
            "max_reconstruction_error": float(
                group["reconstruction_max_abs_error"].max()),
        }
    atomic_json({
        "analysis": "order sensitivity of the gate decomposition",
        "reviewer_items": ["R1.M3", "R2.5", "R3.4"],
        "strand_view": args.suffix,
        "coverage": coverage,
        "spread_across_orders": spread,
        "interpretation": (
            "The three components sum to the same total along every path; only "
            "their split differs, because the interaction between a moved "
            "sequence representation and a moved gate is charged to whichever "
            "moves second. Variance shares are therefore a description of one "
            "model's internal arithmetic, not a partition of biological "
            "causes, and they do not sum to one because the components are "
            "correlated."),
    }, args.output_dir / "order_permutation_summary.json")
    LOGGER.info("wrote outputs to %s", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
