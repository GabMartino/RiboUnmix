"""Observation-only QC scores and frozen references for relative-only v2.

``quality_rank_score`` is a sum of component ranks, lower is better. It is
not an overall rank or an estimate of inverse sampling variance. No kinetic,
occupancy, or capture truth is accepted by these functions.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from Utils.quality_selection_experiments import inverse_quality_score_weights


UNAVAILABLE_COMPONENTS = (
    "periodicity", "cds_enrichment", "rpf_length_center", "rpf_length_spread",
    "star_unique_mapping", "star_total_mapping", "rtrna_contamination",
)
SCORE_COMPONENTS = ("depth", "transcript_support", "replicate_agreement")


def score_reference(
    table: pd.DataFrame,
    names: list[str],
    power: int = 1,
    *,
    score_column: str = "quality_rank_score",
    lower_is_better: bool = True,
) -> dict[str, float]:
    """Return pi proportional to quality score, in the requested panel order.

    When ``lower_is_better=False`` (e.g. ``score_column="quality_score_01"``),
    weights are proportional to ``score**power`` (preserving continuous [0, 1]
    quality proportions). When ``lower_is_better=True`` (legacy ordinal rank sum
    ``quality_rank_score``), weights are proportional to ``score**(-power)``.
    """
    if not names or len(names) != len(set(names)):
        raise ValueError("Reference names must be nonempty and duplicate-free")
    if not {"dataset", score_column} <= set(table):
        raise ValueError(f"Need dataset and {score_column} columns")
    indexed = table.set_index("dataset")
    if indexed.index.has_duplicates or not set(names) <= set(indexed.index):
        raise ValueError("Duplicate or missing score dataset identities")
    scores = pd.to_numeric(indexed.loc[names, score_column], errors="raise").to_numpy(float)
    if not np.isfinite(scores).all() or np.any(scores <= 0.0):
        raise ValueError(f"Quality scores in {score_column!r} must be finite and strictly positive")
    if lower_is_better:
        raw = inverse_quality_score_weights(scores, power)
    else:
        if int(power) < 1:
            raise ValueError("Quality score power must be >= 1")
        raw = np.power(scores, float(power))
    pi = raw / raw.sum()
    return dict(zip(names, map(float, pi), strict=True))


def observable_qc(
    rows: Iterable[tuple[str, np.ndarray, np.ndarray]],
    training_ids: set[str],
    masks: Mapping[str, np.ndarray],
    *,
    support_reads: int = 10,
    support_mode: str = "both_replicas",
) -> dict[str, float | int]:
    """Score two integer count replicas on the fixed training codon domain.

    Each transcript votes once in depth and agreement summaries. Constant or
    all-zero replicas have undefined PCC; they receive -1 in the agreement
    aggregate and are counted explicitly, rather than selectively omitted.
    Low coverage is reported, but not ranked a second time on top of depth.
    """
    if support_reads < 1 or not training_ids:
        raise ValueError("Need training IDs and a positive support threshold")
    if support_mode not in {"both_replicas", "mean_replica"}:
        raise ValueError(f"Unknown support_mode: {support_mode!r}")
    seen, depths, agreement, coverages = set(), [], [], []
    supported = valid_corr = zeros = 0
    rep1_total_reads = 0.0
    rep2_total_reads = 0.0
    for tid, a, b in rows:
        if tid not in training_ids:
            continue
        if tid in seen:
            raise ValueError(f"Duplicate training observation: {tid}")
        seen.add(tid)
        mask = np.asarray(masks[tid], dtype=bool)
        if mask.shape != a.shape or b.shape != a.shape or not mask.any():
            raise ValueError(f"Incompatible count/domain shape: {tid}")
        if any(not np.isfinite(v).all() or np.any(v < 0) or np.any(v != np.floor(v)) for v in (a, b)):
            raise ValueError("QC needs nonnegative integer raw counts")
        x, y = np.asarray(a[mask], float), np.asarray(b[mask], float)
        sx, sy = float(x.sum()), float(y.sum())
        rep1_total_reads += sx
        rep2_total_reads += sy
        depths.append(float((x.mean() + y.mean()) / 2))
        coverages.append(float(((x > 0).mean() + (y > 0).mean()) / 2))
        if support_mode == "mean_replica":
            supported += int(0.5 * (sx + sy) >= support_reads)
        else:
            supported += int(min(sx, sy) >= support_reads)
        zeros += int(sx + sy == 0)
        x, y = x - x.mean(), y - y.mean()
        norm = float(np.linalg.norm(x) * np.linalg.norm(y))
        if norm > 0:
            agreement.append(float(np.clip(np.dot(x, y) / norm, -1, 1)))
            valid_corr += 1
        else:
            agreement.append(-1.0)
    if seen != training_ids:
        raise ValueError(f"QC training cohort incomplete ({len(seen)}/{len(training_ids)})")
    n = len(seen)
    ratio = max(rep2_total_reads, 1.0) / max(rep1_total_reads, 1.0)
    half_log_ratio = 0.5 * float(np.log(ratio))
    return {"training_transcripts": n, "depth": float(np.median(depths)),
            "transcript_support": supported / n, "replicate_agreement": float(np.median(agreement)),
            "valid_replica_pcc_fraction": valid_corr / n,
            "zero_fraction": 1 - float(np.mean(coverages)), "all_zero_pair_fraction": zeros / n,
            "rep1_total_reads": int(round(rep1_total_reads)),
            "rep2_total_reads": int(round(rep2_total_reads)),
            "replica_depth_ratio_rep2_over_rep1": float(ratio),
            "replica_log_offset_rep1": -half_log_ratio,
            "replica_log_offset_rep2": +half_log_ratio}


def add_continuous_quality_scores(frame: pd.DataFrame) -> pd.DataFrame:
    """Add continuous [0, 1] component scores and geometric quality_score_01 within each exposure."""
    def _norm_pos(series: pd.Series, floor: float) -> pd.Series:
        clipped = series.astype(float).clip(lower=floor)
        denom = float(clipped.max())
        return clipped / max(denom, floor)

    frame["score_depth_01"] = frame.groupby("exposure", group_keys=False)["depth"].transform(
        lambda s: _norm_pos(s, 1e-4)
    )
    frame["score_transcript_support_01"] = frame.groupby("exposure", group_keys=False)["transcript_support"].transform(
        lambda s: _norm_pos(s, 1e-4)
    )
    frame["score_replicate_agreement_01"] = frame.groupby("exposure", group_keys=False)["replicate_agreement"].transform(
        lambda s: _norm_pos(s, 1e-3)
    )
    frame["quality_score_01"] = (
        frame["score_depth_01"]
        * frame["score_transcript_support_01"]
        * frame["score_replicate_agreement_01"]
    ) ** (1.0 / 3.0)
    frame["quality_weight_pi_01"] = frame.groupby("exposure", group_keys=False)["quality_score_01"].transform(
        lambda s: s / s.sum()
    )
    return frame


def component_score_table(records: list[dict]) -> pd.DataFrame:
    """Compute both continuous [0, 1] geometric quality scores and legacy component ranks.

    Ties use average ranks. Missing component values are errors, not invented measurements.
    """
    frame = pd.DataFrame(records)
    if frame.empty or frame.duplicated(["exposure", "dataset"]).any():
        raise ValueError("Empty/duplicated synthetic QC table")
    if not np.isfinite(frame[list(SCORE_COMPONENTS)].to_numpy(float)).all():
        raise ValueError("Synthetic QC components must be finite")
    frame = add_continuous_quality_scores(frame)
    for component in SCORE_COMPONENTS:
        frame[f"rank_{component}"] = frame.groupby("exposure")[component].rank(method="average", ascending=False)
    frame["rank_component_count"] = len(SCORE_COMPONENTS)
    frame["quality_rank_score"] = frame[[f"rank_{c}" for c in SCORE_COMPONENTS]].sum(axis=1)
    frame["score_scope"] = "training_only_three_observable_components"
    frame["unavailable_components"] = ",".join(UNAVAILABLE_COMPONENTS)
    return frame.sort_values(["exposure", "dataset"]).reset_index(drop=True)


def read_score_reference(
    path: Path,
    names: list[str],
    power: int = 1,
    *,
    score_column: str = "quality_rank_score",
    lower_is_better: bool = True,
) -> dict[str, float]:
    """Load either a real or a synthetic score TSV and derive explicit pi."""
    return score_reference(
        pd.read_csv(path, sep="\t"),
        names,
        power,
        score_column=score_column,
        lower_is_better=lower_is_better,
    )
