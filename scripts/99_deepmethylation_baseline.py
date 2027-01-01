#!/usr/bin/env python3
"""Adapted DeepMethylation baseline (R3.1, R2.7).

Reviewer 3 asks for a comparison against a recent method with similar inputs
and purpose, DeepMethylation in particular, rather than only against CpGenie
and DeepCpG from 2017. This module reimplements the published architecture and
trains it on OUR splits and OUR cohort targets, which is the only comparison
that isolates the method: running published weights on our test chromosomes
would compare two different training distributions, and in this case would not
even be held out, because DeepMethylation's published training chromosomes
include 8 and 9 -- our test split. No claim of held-out evaluation of the
published weights on chromosomes 8 or 9 is defensible, and none is made here.

What follows the published protocol
  * 414-base sequence input: 207 bases on each flank, with the central CpG
    dinucleotide REMOVED, so the model cannot read the CpG it is predicting.
  * Four convolutional layers over the one-hot sequence.
  * A separate branch for the annotation features, concatenated with the
    sequence representation before the output layer.
  * A linear output head predicting the continuous beta value, trained with
    mean squared error. This is regression, not the binary call; the ROC-AUC
    we report for it is derived by thresholding the predicted beta at 0.5,
    exactly as for our own regression head, and is NOT a trained classifier.

Material departures from the published protocol, every one deliberate
  1. ANNOTATION FEATURES ARE NOT THE ORIGINAL ONES. The published annotation
     branch uses its own feature set, which is not distributed in a form we
     can reproduce against TCGA-BRCA breast epithelium. We substitute our own
     18-dimensional context vector (nine reference signals plus nine
     missingness masks). This is therefore a FEATURE-MATCHED ADAPTATION: it
     asks whether the published architecture, given the same information our
     model sees, does better or worse. It does not reproduce the published
     model's own inputs, and any difference confounds architecture with
     features. Stated plainly wherever the number appears.
  2. Targets are our cohort-median beta values over 97 TCGA normal breast
     samples, not the original study's targets.
  3. Splits are our chromosome-held-out splits.
  4. Hyperparameters other than the input geometry were not tuned; defaults
     follow the published description where it is specific and our own fusion
     settings where it is not. An untuned baseline can understate a method,
     so a loss against our model is weaker evidence than a win.

Subcommands
  train   fit one seed on the train split, select on the validation split
  score   baseline metrics on the test split, and optionally paired variant
          scoring restricted to the shared receptive window
  selftest  run the model and the 414-base construction on synthetic data of
          the correct shape, to verify the implementation and measure
          throughput without any real data present
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger("deepmethylation")

# Published input geometry.
FLANK = 207
SEQUENCE_LENGTH = 2 * FLANK  # 414, the central CpG excluded
BASES = "ACGT"
BASE_INDEX = {b: i for i, b in enumerate(BASES)}

TABULAR_FEATURES = [
    "Ref_ATAC_Signal", "Ref_H3K4me3_Signal", "Ref_H3K27ac_Signal",
    "Ref_H3K27me3_Signal", "Ref_H3K9me3_Signal", "Ref_H3K36me3_Signal",
    "Ref_H3K4me1_Signal", "Target_Base_PhyloP_100way_1",
    "Target_Base_PhyloP_100way_2",
]
MISSING_FEATURES = [f"{n}_Missing" for n in TABULAR_FEATURES]
ANNOTATION_DIM = len(TABULAR_FEATURES) + len(MISSING_FEATURES)


# --------------------------------------------------------------------------
# sequence construction
# --------------------------------------------------------------------------
def flanks_without_cpg(sequence: str, flank: int = FLANK) -> str:
    """The published input: `flank` bases either side, central CpG dropped.

    The stored sequence is CpG-centered with the C at index len//2 - 1 and the
    G at len//2, the convention used throughout this repository (for a 1,000-bp
    window the CpG sits at 499 and 500). The two central bases are removed, so
    a model cannot reach the dinucleotide whose methylation it predicts.
    """
    sequence = sequence.upper()
    if len(sequence) < 2 * flank + 2:
        raise ValueError(
            f"need at least {2 * flank + 2} bases, got {len(sequence)}")
    centre_right = len(sequence) // 2          # index of the G
    centre_left = centre_right - 1             # index of the C
    left = sequence[centre_left - flank:centre_left]
    right = sequence[centre_right + 1:centre_right + 1 + flank]
    if len(left) != flank or len(right) != flank:
        raise ValueError("flank extraction fell off the end of the sequence")
    return left + right


def one_hot(sequence: str) -> np.ndarray:
    """(4, L) one-hot. Any non-ACGT base becomes an all-zero column."""
    out = np.zeros((4, len(sequence)), dtype=np.float32)
    for position, base in enumerate(sequence):
        index = BASE_INDEX.get(base)
        if index is not None:
            out[index, position] = 1.0
    return out


def verify_cpg_removed(sequence: str, built: str, flank: int = FLANK) -> bool:
    """Check the dropped bases really were the central CpG."""
    sequence = sequence.upper()
    centre_right = len(sequence) // 2
    return sequence[centre_right - 1:centre_right + 1] == "CG" and len(built) == 2 * flank


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
def build_model(annotation_dim: int = ANNOTATION_DIM, dropout: float = 0.2):
    import torch
    from torch import nn

    class DeepMethylationAdapted(nn.Module):
        """Four convolutional layers plus an annotation branch, linear head."""

        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(4, 64, kernel_size=8, padding=4), nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Conv1d(64, 128, kernel_size=8, padding=4), nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Conv1d(128, 128, kernel_size=4, padding=2), nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Conv1d(128, 256, kernel_size=4, padding=2), nn.ReLU(),
                nn.AdaptiveMaxPool1d(1),
            )
            self.annotation = nn.Sequential(
                nn.Linear(annotation_dim, 64), nn.ReLU(),
                nn.Linear(64, 64), nn.ReLU(),
            )
            self.dropout = nn.Dropout(dropout)
            # Linear output on the continuous beta scale. NOTE: this is a
            # DEPARTURE from the published primary formulation, which predicts
            # methylation STATUS as a probability (AUROC 0.909) and reports a
            # regression variant only as a secondary extension.
            self.head = nn.Linear(256 + 64, 1)

        def forward(self, sequence, annotation):
            s = self.conv(sequence).squeeze(-1)
            a = self.annotation(annotation)
            return self.head(self.dropout(torch.cat([s, a], dim=1))).squeeze(-1)

    return DeepMethylationAdapted()


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def build_dataset(path: Path, limit: int = 0):
    import torch
    from torch.utils.data import TensorDataset

    required = (["probeID", "Healthy_5000bp_DNA", "Median_Beta"]
                + TABULAR_FEATURES + MISSING_FEATURES)
    frame = pd.read_csv(path, usecols=lambda c: c in set(required), low_memory=False)
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise SystemExit(f"{path} is missing columns: {missing}")
    if limit:
        frame = frame.head(limit)

    sequences = np.stack([
        one_hot(flanks_without_cpg(str(s))) for s in frame["Healthy_5000bp_DNA"]
    ])
    annotation = np.concatenate([
        frame[TABULAR_FEATURES].to_numpy(np.float32),
        frame[MISSING_FEATURES].to_numpy(np.float32),
    ], axis=1)
    target = frame["Median_Beta"].to_numpy(np.float32)
    dataset = TensorDataset(torch.from_numpy(sequences),
                            torch.from_numpy(annotation),
                            torch.from_numpy(target))
    return dataset, frame["probeID"].astype(str).to_numpy()


def standardiser(dataset):
    """Mean and SD of the annotation features, from the TRAINING split only."""
    annotation = dataset.tensors[1].numpy()
    mean = annotation.mean(axis=0)
    sd = annotation.std(axis=0)
    sd[sd < 1e-6] = 1.0
    return mean.astype(np.float32), sd.astype(np.float32)


# --------------------------------------------------------------------------
# train / score
# --------------------------------------------------------------------------
def run_train(args) -> int:
    import torch
    from torch.utils.data import DataLoader

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu"
                          else "cpu")
    if args.device == "cuda" and device.type != "cuda":
        raise SystemExit("--device cuda requested but CUDA is unavailable")

    train_set, _ = build_dataset(args.train_path, args.limit)
    val_set, _ = build_dataset(args.val_path, args.limit)
    mean, sd = standardiser(train_set)

    model = build_model(dropout=args.dropout).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_function = torch.nn.MSELoss()
    mean_t = torch.from_numpy(mean).to(device)
    sd_t = torch.from_numpy(sd).to(device)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, drop_last=False)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    history = []
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_started = time.time()
        seen = 0
        for sequence, annotation, target in train_loader:
            sequence = sequence.to(device, non_blocking=True)
            annotation = ((annotation.to(device) - mean_t) / sd_t)
            target = target.to(device)
            optimiser.zero_grad(set_to_none=True)
            loss = loss_function(model(sequence, annotation), target)
            loss.backward()
            optimiser.step()
            seen += len(target)
        train_seconds = time.time() - epoch_started

        model.eval()
        predictions, targets = [], []
        with torch.no_grad():
            for sequence, annotation, target in val_loader:
                sequence = sequence.to(device)
                annotation = ((annotation.to(device) - mean_t) / sd_t)
                predictions.append(model(sequence, annotation).cpu().numpy())
                targets.append(target.numpy())
        predicted = np.clip(np.concatenate(predictions), 0.0, 1.0)
        observed = np.concatenate(targets)
        beta_mae = float(np.mean(np.abs(predicted - observed)))
        history.append({
            "epoch": epoch, "val_beta_mae": beta_mae,
            "train_seconds": train_seconds,
            "examples_per_second": seen / train_seconds if train_seconds else None,
        })
        LOGGER.info("epoch %d  val beta MAE %.4f  %.0f examples/s",
                    epoch, beta_mae, seen / train_seconds if train_seconds else 0)
        if beta_mae < best:
            best = beta_mae
            torch.save({"model_state_dict": model.state_dict(),
                        "annotation_mean": mean, "annotation_sd": sd,
                        "seed": args.seed, "val_beta_mae": beta_mae,
                        "epoch": epoch},
                       save_dir / "best_weights.pth")

    payload = {
        "model": "DeepMethylation, adapted: feature-matched, our splits and targets",
        "sequence_length": SEQUENCE_LENGTH, "flank": FLANK,
        "central_cpg_removed": True,
        "objective": "MSE on continuous beta, linear output head",
        "seed": args.seed, "epochs": args.epochs,
        "best_val_beta_mae": best,
        "total_seconds": time.time() - started,
        "history": history,
        "departures_from_published_protocol": [
            "annotation features are ours, not the original ones "
            "(feature-matched adaptation; confounds architecture with features)",
            "targets are TCGA-BRCA cohort-median beta over 97 normal samples",
            "splits are our chromosome-held-out splits",
            "hyperparameters other than input geometry were not tuned",
        ],
        "not_claimed": "no held-out evaluation of the PUBLISHED weights; the "
                       "published training chromosomes include 8 and 9",
    }
    with (save_dir / "run_summary.json").open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    LOGGER.info("best validation beta MAE %.4f; wrote %s", best, save_dir)
    return 0


def run_score(args) -> int:
    import torch
    from torch.utils.data import DataLoader
    from sklearn.metrics import roc_auc_score

    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu"
                          else "cpu")
    state = torch.load(args.weights_path, map_location="cpu", weights_only=False)
    model = build_model()
    model.load_state_dict(state["model_state_dict"], strict=True)
    model = model.to(device).eval()
    mean = torch.from_numpy(np.asarray(state["annotation_mean"], np.float32)).to(device)
    sd = torch.from_numpy(np.asarray(state["annotation_sd"], np.float32)).to(device)

    test_set, probes = build_dataset(args.test_path, args.limit)
    loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)
    predictions, targets = [], []
    with torch.no_grad():
        for sequence, annotation, target in loader:
            sequence = sequence.to(device)
            annotation = (annotation.to(device) - mean) / sd
            predictions.append(model(sequence, annotation).cpu().numpy())
            targets.append(target.numpy())
    predicted = np.clip(np.concatenate(predictions), 0.0, 1.0)
    observed = np.concatenate(targets)

    epsilon = 1e-4
    def to_m(beta):
        clipped = np.clip(beta, epsilon, 1 - epsilon)
        return np.log2(clipped / (1 - clipped))

    metrics = {
        "n_probes": int(len(observed)),
        "beta_mae": float(np.mean(np.abs(predicted - observed))),
        "beta_rmse": float(np.sqrt(np.mean((predicted - observed) ** 2))),
        "m_mae": float(np.mean(np.abs(to_m(predicted) - to_m(observed)))),
        "m_rmse": float(np.sqrt(np.mean((to_m(predicted) - to_m(observed)) ** 2))),
        "roc_auc_from_thresholded_regression": float(
            roc_auc_score((observed > 0.5).astype(int), predicted)),
        "roc_auc_note": "derived by thresholding the regression output at 0.5; "
                        "this model has no trained classification head, unlike "
                        "the SilentMethyl arms",
    }
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"probeID": probes, "true_beta": observed,
                  "pred_beta": predicted}).to_csv(
        output / "predictions.csv", index=False)
    with (output / "test_metrics.json").open("w") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)
        handle.write("\n")
    LOGGER.info("test beta MAE %.4f on %d probes", metrics["beta_mae"],
                metrics["n_probes"])
    LOGGER.info("compare only on probes both models scored; see "
                "--compare-to for the paired comparison")

    if args.compare_to:
        ours = pd.read_csv(args.compare_to)
        column = next((c for c in ("pred_beta_rc_avg", "pred_beta") if c in ours), None)
        if column is None:
            raise SystemExit(f"{args.compare_to} has no recognised prediction column")
        merged = pd.DataFrame({"probeID": probes, "true_beta": observed,
                               "deepmethylation": predicted}).merge(
            ours[["probeID", column]].rename(columns={column: "silentmethyl"}),
            on="probeID", how="inner")
        ours_error = (merged["silentmethyl"] - merged["true_beta"]).abs()
        theirs_error = (merged["deepmethylation"] - merged["true_beta"]).abs()
        difference = theirs_error - ours_error
        comparison = {
            "common_probes": int(len(merged)),
            "silentmethyl_beta_mae": float(ours_error.mean()),
            "deepmethylation_beta_mae": float(theirs_error.mean()),
            "paired_mean_difference_deepmethylation_minus_silentmethyl":
                float(difference.mean()),
            "paired_difference_note": "positive favours SilentMethyl; paired on "
                                      "identical probes, so it is a within-locus "
                                      "comparison, not two independent averages",
        }
        with (output / "paired_comparison.json").open("w") as handle:
            json.dump(comparison, handle, indent=2, sort_keys=True)
            handle.write("\n")
        LOGGER.info("paired on %d common probes: ours %.4f, theirs %.4f",
                    comparison["common_probes"],
                    comparison["silentmethyl_beta_mae"],
                    comparison["deepmethylation_beta_mae"])
    return 0


def substitute_allele(sequence: str, window_index: int, ref: str, alt: str,
                      flank: int = FLANK) -> tuple[str, str]:
    """Return (reference, alternate) 414-base inputs for one variant-CpG pair.

    `window_index` is the variant's 0-based offset into the STORED sequence,
    the same convention `20_variant_scoring.py` uses (Mutation_Window_Index).
    The reference base at that offset is checked against `ref` before the
    substitution, and a mismatch is an error rather than a silent skip.

    Returns None when the variant cannot be represented in this model's input:
    either it falls outside the 207 bases either side of the CpG, or it hits
    one of the two central bases that the published geometry removes. Both are
    real limits of the published architecture, not defects of this adaptation,
    and both are counted rather than quietly dropped.
    """
    sequence = sequence.upper()
    ref, alt = ref.upper(), alt.upper()
    centre_right = len(sequence) // 2
    centre_left = centre_right - 1
    if sequence[window_index] != ref:
        raise ValueError(
            f"reference base mismatch at offset {window_index}: stored "
            f"{sequence[window_index]}, expected {ref}")
    if window_index in (centre_left, centre_right):
        return None                       # the target CpG itself
    if not (centre_left - flank <= window_index < centre_right + 1 + flank):
        return None                       # beyond +/-207 bp
    mutated = sequence[:window_index] + alt + sequence[window_index + 1:]
    return flanks_without_cpg(sequence, flank), flanks_without_cpg(mutated, flank)


def run_delta(args) -> int:
    """Delta DeepMethylation (DDM): the published variant-effect procedure.

    Quoting the paper: a variant allele is introduced into the sequence
    flanking a CpG, both sequences are passed through the trained model, and
    the effect is the difference of the predicted values. That is a plain
    forward-pass difference with nothing proprietary in it, and it is
    structurally identical to SilentMethyl's paired allelic scoring, which is
    what makes the head-to-head meaningful.

    Two caveats travel with every number this produces.

    Coverage. The published input reaches only 207 bases either side of the
    CpG, so pairs further out cannot be scored at all, and variants that hit
    the target CpG cannot be represented because the geometry removes those
    bases. Any comparison against SilentMethyl must therefore be restricted to
    the pairs BOTH models can score, and the counts are written to the summary
    so the restriction is visible.

    Scale. The published model predicts methylation STATUS as a probability,
    so its published deltas are changes in probability. This adaptation
    regresses continuous beta, so its deltas are changes in beta. They are not
    the same quantity, and the difference is a departure from the published
    formulation rather than a reproduction of it.
    """
    import torch

    device = choose_device(args.device)
    pairs = pd.read_csv(args.pairs_path, low_memory=False)
    needed = {"probeID", "Ref", "Alt", "Mutation_Window_Index"}
    absent = needed - set(pairs.columns)
    if absent:
        raise SystemExit(f"{args.pairs_path} is missing columns: {sorted(absent)}")

    wanted = set(pairs["probeID"].astype(str))
    sequences: dict[str, str] = {}
    annotations: dict[str, np.ndarray] = {}
    columns = ["probeID", "Healthy_5000bp_DNA"] + TABULAR_FEATURES + MISSING_FEATURES
    for chunk in pd.read_csv(args.probe_source, usecols=lambda c: c in set(columns),
                             chunksize=20_000, low_memory=False):
        keep = chunk[chunk["probeID"].astype(str).isin(wanted)]
        for _, row in keep.iterrows():
            probe = str(row["probeID"])
            sequences[probe] = str(row["Healthy_5000bp_DNA"])
            annotations[probe] = np.concatenate([
                row[TABULAR_FEATURES].to_numpy(np.float32),
                row[MISSING_FEATURES].to_numpy(np.float32)])
    LOGGER.info("sequences found for %d of %d probes", len(sequences), len(wanted))

    state = torch.load(args.weights_path, map_location="cpu")
    model = build_model()
    model.load_state_dict(state["model"] if "model" in state else state)
    model.to(device).eval()
    mean = np.asarray(state.get("annotation_mean", 0.0), dtype=np.float32)
    sd = np.asarray(state.get("annotation_sd", 1.0), dtype=np.float32)

    counters = {"scored": 0, "probe_missing": 0, "outside_window": 0,
                "alters_target_cpg": 0, "reference_mismatch": 0}
    rows, batch = [], []

    def flush():
        if not batch:
            return
        ref_x = torch.from_numpy(np.stack([b[0] for b in batch])).to(device)
        alt_x = torch.from_numpy(np.stack([b[1] for b in batch])).to(device)
        ann = torch.from_numpy(np.stack([b[2] for b in batch])).to(device)
        with torch.no_grad():
            ref_p = model(ref_x, ann).squeeze(-1).cpu().numpy()
            alt_p = model(alt_x, ann).squeeze(-1).cpu().numpy()
        for (_, _, _, meta), r, a in zip(batch, ref_p, alt_p):
            rows.append({**meta, "DDM_Ref_Beta": float(r),
                         "DDM_Alt_Beta": float(a),
                         "DDM_Predicted_Delta_Beta": float(a - r)})
        batch.clear()

    for _, row in pairs.iterrows():
        probe = str(row["probeID"])
        if probe not in sequences:
            counters["probe_missing"] += 1
            continue
        try:
            built = substitute_allele(sequences[probe],
                                      int(row["Mutation_Window_Index"]),
                                      str(row["Ref"]), str(row["Alt"]))
        except ValueError:
            counters["reference_mismatch"] += 1
            continue
        if built is None:
            centre = len(sequences[probe]) // 2
            if int(row["Mutation_Window_Index"]) in (centre - 1, centre):
                counters["alters_target_cpg"] += 1
            else:
                counters["outside_window"] += 1
            continue
        reference, alternate = built
        ann = (annotations[probe] - mean) / np.where(sd == 0, 1.0, sd)
        meta = {c: row[c] for c in pairs.columns
                if c in {"Pair_UID", "probeID", "Variant_ID", "Ref", "Alt",
                         "abs_distance_bp", "cpg_chr", "cpg_pos_hg38"}}
        batch.append((one_hot(reference), one_hot(alternate),
                      ann.astype(np.float32), meta))
        counters["scored"] += 1
        if len(batch) >= args.batch_size:
            flush()
    flush()

    if not rows:
        raise SystemExit("no pairs could be scored; see the counters above")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    atomic_csv(pd.DataFrame(rows), out / "ddm_pair_scores.csv")
    atomic_json({
        "analysis": "Delta DeepMethylation (DDM) variant scoring",
        "reviewer_items": ["R3.1"],
        "counters": counters,
        "pairs_in": int(len(pairs)),
        "weights_path": str(args.weights_path),
        "flank_bp": FLANK,
        "caveats": [
            "coverage: the published input reaches only 207 bases either side "
            "of the CpG, so any comparison against SilentMethyl must be "
            "restricted to pairs both models can score; see counters",
            "variants altering the target CpG cannot be represented, because "
            "the published geometry removes those two bases",
            "scale: the published model emits a methylation probability and "
            "its deltas are probability changes; this adaptation regresses "
            "continuous beta, so its deltas are beta changes. Not the same "
            "quantity as the published DDM",
            "the annotation branch carries our context features, not the "
            "original study's, so any difference confounds architecture with "
            "features",
        ],
    }, out / "ddm_summary.json")
    LOGGER.info("scored %d pairs; wrote %s", counters["scored"], out)
    for key, value in counters.items():
        LOGGER.info("  %-22s %d", key, value)
    return 0


def run_selftest(args) -> int:
    """Verify the implementation with no real data present.

    Checks the 414-base construction against a sequence whose centre is a
    known CpG, confirms the central dinucleotide is absent from the model's
    input, then times a forward and backward pass so a cluster run can be
    budgeted before any data exists.
    """
    import torch

    rng = np.random.default_rng(0)
    # A synthetic 1,000-bp window with a CpG at 499/500, our stored convention.
    body = list(rng.choice(list("ACGT"), size=1000))
    body[499], body[500] = "C", "G"
    sequence = "".join(body)
    built = flanks_without_cpg(sequence)

    checks = {
        "input_length_is_414": len(built) == SEQUENCE_LENGTH,
        "central_cpg_detected_in_source": verify_cpg_removed(sequence, built),
        "left_flank_matches_source": built[:FLANK] == sequence[499 - FLANK:499],
        "right_flank_matches_source": built[FLANK:] == sequence[501:501 + FLANK],
        "central_cpg_excluded": built[:FLANK][-1] == sequence[498]
                                and built[FLANK][0] == sequence[501],
    }
    for name, passed in checks.items():
        LOGGER.info("%-34s %s", name, "ok" if passed else "FAILED")
    if not all(checks.values()):
        raise SystemExit("the 414-base construction is wrong; fix before training")

    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu"
                          else "cpu")
    model = build_model().to(device)
    parameters = sum(p.numel() for p in model.parameters())
    LOGGER.info("parameters: %d (%.2f M)", parameters, parameters / 1e6)

    batch = args.batch_size
    sequences = torch.from_numpy(
        np.stack([one_hot(built) for _ in range(batch)])).to(device)
    annotation = torch.randn(batch, ANNOTATION_DIM, device=device)
    target = torch.rand(batch, device=device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_function = torch.nn.MSELoss()

    for _ in range(3):  # warm up
        optimiser.zero_grad(set_to_none=True)
        loss_function(model(sequences, annotation), target).backward()
        optimiser.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.time()
    steps = args.selftest_steps
    for _ in range(steps):
        optimiser.zero_grad(set_to_none=True)
        loss_function(model(sequences, annotation), target).backward()
        optimiser.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - started

    per_second = steps * batch / elapsed
    train_rows = 345_359
    payload = {
        "device": device.type,
        "parameters": int(parameters),
        "batch_size": batch,
        "steps_timed": steps,
        "seconds": elapsed,
        "examples_per_second": per_second,
        "projected_seconds_per_epoch_on_345359_train_rows":
            train_rows / per_second,
        "projected_hours_for_10_epochs": train_rows * 10 / per_second / 3600,
        "checks": checks,
        "caveat": "throughput measured on synthetic data with one repeated "
                  "batch, so it excludes data loading and one-hot encoding; "
                  "treat it as an optimistic lower bound on epoch time",
    }
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "selftest.json").open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    LOGGER.info("%.0f examples/s -> %.2f h for 10 epochs on %d training rows",
                per_second, payload["projected_hours_for_10_epochs"], train_rows)
    LOGGER.info("wrote %s", output / "selftest.json")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--batch-size", type=int, default=128)
    common.add_argument("--num-workers", type=int, default=4)
    common.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    common.add_argument("--limit", type=int, default=0,
                        help="Use only the first N rows, for a quick pilot.")

    t = sub.add_parser("train", parents=[common])
    t.add_argument("--train-path", type=Path,
                   default=Path("data/datafiles_breast_epithelium/train.csv"))
    t.add_argument("--val-path", type=Path,
                   default=Path("data/datafiles_breast_epithelium/val.csv"))
    t.add_argument("--save-dir", type=Path,
                   default=Path("checkpoints_revision/deepmethylation_seed42"))
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--epochs", type=int, default=10)
    t.add_argument("--learning-rate", type=float, default=1e-3)
    t.add_argument("--dropout", type=float, default=0.2)

    s = sub.add_parser("score", parents=[common])
    s.add_argument("--test-path", type=Path,
                   default=Path("data/datafiles_breast_epithelium/test.csv"))
    s.add_argument("--weights-path", type=Path, required=True)
    s.add_argument("--output-dir", type=Path,
                   default=Path("results/journal/ablation_breast_epithelium/"
                                "deepmethylation/seed42"))
    s.add_argument("--compare-to", type=Path, default=None,
                   help="Our predictions.csv, for a paired comparison on "
                        "probes both models scored.")

    d = sub.add_parser("delta", parents=[common])
    d.add_argument("--pairs-path", type=Path, required=True,
                   help="scoring pairs CSV, the same input 20_variant_scoring "
                        "consumes (needs probeID, Ref, Alt, "
                        "Mutation_Window_Index)")
    d.add_argument("--probe-source", type=Path, required=True,
                   help="split CSV holding Healthy_5000bp_DNA per probeID")
    d.add_argument("--weights-path", type=Path, required=True)
    # NOTE: --batch-size comes from `common`; redefining it here raised
    # argparse.ArgumentError at parse time.
    d.add_argument("--output-dir", type=Path, required=True)

    c = sub.add_parser("selftest", parents=[common])
    c.add_argument("--selftest-steps", type=int, default=50)
    c.add_argument("--output-dir", type=Path,
                   default=Path("results/journal/ablation_breast_epithelium/"
                                "deepmethylation"))
    return p.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    if args.command == "train":
        return run_train(args)
    if args.command == "score":
        return run_score(args)
    if args.command == "delta":
        return run_delta(args)
    return run_selftest(args)


if __name__ == "__main__":
    raise SystemExit(main())
