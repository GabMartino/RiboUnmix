"""Shared deterministic data loading, sequence encodings, footprint motif extraction,
and evaluation metrics for external competitor baselines (Tier 1 & Tier 2).

Guarantees 100% identical train/validation/test transcript splits, sequence encodings,
raw integer count profiles, training-only QC rankings, and evaluation metrics as
RiboUnmix v2 without any test-set or ground-truth leakage.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.signal import find_peaks
import torch
import yaml

from Utils.ribounmix_postprocessing import (
    compute_exposure_normalized_yield_weights,
    mean_one,
)
from Utils.ribounmix_source_counts import iter_selected_source_triplets

ROOT = Path(__file__).resolve().parents[2]

CAMPAIGN_ROOTS: dict[str, Path] = {
    "balanced": ROOT / "results/ribounmix_realistic_tasep_reformulations_123_nb_only_learned_alpha_b32_seed42",
    "imbalanced": ROOT / "results/ribounmix_realistic_tasep_replica_imbalance_quality_b32_seed42",
    "mixed_depth": ROOT / "results/ribounmix_realistic_tasep_mixed_depth_quality_b32_seed42",
}

CAPTURE_ROOTS: dict[str, Path] = {
    "balanced": ROOT / "Datasets/Synthetic_realistic_tasep_capture_data",
    "imbalanced": ROOT / "Datasets/Synthetic_realistic_tasep_capture_replica_imbalance_data",
    "mixed_depth": ROOT / "Datasets/Synthetic_realistic_tasep_capture_data",
}

MIXED_DEPTH_DESIGN = ROOT / "config/experiment_designs/ribounmix_realistic_tasep_mixed_depth_quality.yaml"


@dataclass(frozen=True)
class SequenceTables:
    """Lookup tables matching RiboUnmixMultiDataset's 97-dim codon features."""
    codon_to_id: dict[str, int]
    id_to_codon: dict[int, str]
    nt_base_to_id: dict[str, int]
    codon_feature_lut: np.ndarray      # (64, 97) float32: [3*nt(4), codon(64), aa(21)]
    codon_nt_ids: np.ndarray           # (64, 3) int64
    codon_aa_ids: np.ndarray           # (64,) int64
    num_codons: int = 64
    num_motifs_with_boundary: int = 65  # 0..63 = 3-mers, 64 = incomplete CDS boundary


def load_sequence_tables(encodings_dir: Path | None = None) -> SequenceTables:
    enc_dir = encodings_dir or (ROOT / "Datasets/encodings")
    nt_enc = yaml.safe_load((enc_dir / "nt_encoding.yaml").read_text())
    codon2aa = yaml.safe_load((enc_dir / "codon2aa.yaml").read_text())
    codon_enc = yaml.safe_load((enc_dir / "codon_encoding.yaml").read_text())
    aa_enc = yaml.safe_load((enc_dir / "aa_encoding.yaml").read_text())

    nt_items = list(nt_enc.items())
    nt_dim = len(nt_items[0][1])
    nt_base_to_id = {str(b).upper(): int(np.argmax(np.asarray(v))) for b, v in nt_items}
    num_codons = len(codon_enc)
    n_aa = len(aa_enc)
    if nt_dim != 4 or num_codons != 64 or n_aa != 21:
        raise ValueError(f"Unexpected encoding dims: nt={nt_dim}, codon={num_codons}, aa={n_aa}")

    codon_to_id = {str(k).upper().replace("U", "T"): int(v) for k, v in codon_enc.items()}
    id_to_codon = {v: k for k, v in codon_to_id.items()}
    aa_map = {str(k): int(v) for k, v in aa_enc.items()}
    codon2aa_clean = {str(k).upper().replace("U", "T"): str(v) for k, v in codon2aa.items()}

    nt_eye = np.eye(nt_dim, dtype=np.float32)
    codon_eye = np.eye(num_codons, dtype=np.float32)
    aa_eye = np.eye(n_aa, dtype=np.float32)

    feature_lut = np.zeros((num_codons, 3 * nt_dim + num_codons + n_aa), dtype=np.float32)
    codon_nt_ids = np.zeros((num_codons, 3), dtype=np.int64)
    codon_aa_ids = np.zeros(num_codons, dtype=np.int64)

    for codon, cid in codon_to_id.items():
        b0, b1, b2 = nt_base_to_id[codon[0]], nt_base_to_id[codon[1]], nt_base_to_id[codon[2]]
        aid = aa_map[codon2aa_clean[codon]]
        codon_nt_ids[cid] = (b0, b1, b2)
        codon_aa_ids[cid] = aid
        feature_lut[cid] = np.concatenate(
            [nt_eye[b0], nt_eye[b1], nt_eye[b2], codon_eye[cid], aa_eye[aid]],
            axis=0,
        )

    return SequenceTables(
        codon_to_id=codon_to_id,
        id_to_codon=id_to_codon,
        nt_base_to_id=nt_base_to_id,
        codon_feature_lut=feature_lut,
        codon_nt_ids=codon_nt_ids,
        codon_aa_ids=codon_aa_ids,
    )


def extract_canonical_footprint_features(
    codons: Sequence[str],
    tables: SequenceTables,
    *,
    u: int = 12,
    v: int = 15,
) -> dict[str, np.ndarray]:
    """Extract codon IDs, E/P/A site codon IDs, and canonical 30-nt [u=12, v=15]
    5' and 3' terminal 3-mer indices from sense codons alone (zero oracle leakage).

    Positions where [3*i - u, 3*i + 3 + v) extends beyond the CDS receive motif ID 64
    (neutral boundary indicator), matching Choros's CDS-interior footprint convention.
    """
    L = len(codons)
    if L < 1:
        raise ValueError("Empty codon sequence")
    codon_ids = np.fromiter((tables.codon_to_id[c] for c in codons), dtype=np.int64, count=L)
    # E-site (i - 1) and A-site (i + 1) codon indices; boundary positions get index 64.
    e_codon_ids = np.empty(L, dtype=np.int64)
    a_codon_ids = np.empty(L, dtype=np.int64)
    e_codon_ids[0] = 64
    e_codon_ids[1:] = codon_ids[:-1]
    a_codon_ids[-1] = 64
    a_codon_ids[:-1] = codon_ids[1:]

    # Base indices in {0, 1, 2, 3} with canonical lexicographic ACGT order for 3-mers
    acgt = {"A": 0, "C": 1, "G": 2, "T": 3}
    seq_str = "".join(codons)
    nt_arr = np.fromiter((acgt[ch] for ch in seq_str), dtype=np.int64, count=3 * L)

    m5 = np.full(L, 64, dtype=np.int64)
    m3 = np.full(L, 64, dtype=np.int64)
    pos = np.arange(L, dtype=np.int64)
    start_nt = 3 * pos - int(u)
    end_nt = 3 * pos + 3 + int(v)
    valid = (start_nt >= 0) & (end_nt <= 3 * L)
    if np.any(valid):
        s_v = start_nt[valid]
        e_v = end_nt[valid]
        m5[valid] = 16 * nt_arr[s_v] + 4 * nt_arr[s_v + 1] + nt_arr[s_v + 2]
        m3[valid] = 16 * nt_arr[e_v - 3] + 4 * nt_arr[e_v - 2] + nt_arr[e_v - 1]

    return {
        "codon_ids": codon_ids,          # (L,) in 0..63
        "e_codon_ids": e_codon_ids,      # (L,) in 0..64
        "a_codon_ids": a_codon_ids,      # (L,) in 0..64
        "m5": m5,                        # (L,) in 0..64
        "m3": m3,                        # (L,) in 0..64
        "interior_mask": valid,          # (L,) bool
    }


def panel_definitions(capture_design_path: Path | None = None) -> dict[str, list[str]]:
    design_p = capture_design_path or (CAPTURE_ROOTS["balanced"] / "capture_design.yaml")
    gen = yaml.safe_load(design_p.read_text())
    panels = {
        m["name"]: [f"artificial_tasep_{m['name']}_{lib['name']}" for lib in gen["libraries"]]
        for m in gen["mechanisms"]
    }
    panels["all_sixteen"] = [name for names in panels.values() for name in names]
    return panels


def resolve_library_exposures(
    campaign: str,
    datasets: Sequence[str],
    depth_or_schedule: float,
    mixed_design_path: Path | None = None,
) -> dict[str, float]:
    """Return per-library sequencing exposure E_d for a cell."""
    if campaign in {"balanced", "imbalanced"}:
        return {name: float(depth_or_schedule) for name in datasets}
    if campaign == "mixed_depth":
        md = yaml.safe_load((mixed_design_path or MIXED_DEPTH_DESIGN).read_text())
        sched_key = str(float(depth_or_schedule))
        if sched_key not in md["mixed_depth_schedules"]:
            raise ValueError(f"Unknown mixed-depth schedule {sched_key!r}")
        lib_exp = md["mixed_depth_schedules"][sched_key]["library_exposures"]
        return {name: float(lib_exp[name]) for name in datasets}
    raise ValueError(f"Unknown campaign {campaign!r}")


def resolve_count_parquet(capture_root: Path, exposure: float, dataset_name: str) -> Path:
    exp_tag = f"exposure_{str(float(exposure)).rstrip('0').rstrip('.').replace('.', 'p')}"
    p = capture_root / exp_tag / f"{dataset_name}_psite_counts_{exp_tag}.parquet"
    if not p.exists():
        raise FileNotFoundError(f"Missing count parquet: {p}")
    return p


@dataclass
class CellDatasetBundle:
    """In-memory, zero-leakage representation of one (campaign, panel, depth) cell."""
    campaign: str
    panel: str
    depth: float
    datasets: list[str]
    library_exposures: np.ndarray        # (D,) float64
    yield_weights: np.ndarray            # (D,) float64 (exposure-normalized training QC yield)
    qc_rank_weights: np.ndarray          # (D,) float64 (1 / quality_rank_score normalized)
    best_qc_library_idx: int             # argmin quality_rank_score (tie-broken by depth)
    best_qc_library_name: str
    folds: dict[str, list[str]]          # {'train': [...], 'validation': [...], 'test': [...]}
    tables: SequenceTables
    features_by_tid: dict[str, dict[str, np.ndarray]]
    # counts_by_tid[tid] -> float32 ndarray of shape (D, 2, L) [library, replica, codon]
    counts_by_tid: dict[str, np.ndarray]


def load_cell_bundle(
    campaign: str,
    panel: str,
    depth: float,
    *,
    campaign_root: Path | None = None,
    capture_root: Path | None = None,
    encodings_dir: Path | None = None,
) -> CellDatasetBundle:
    """Load exact frozen sequences, folds, training QC weights, and raw replica counts."""
    c_root = campaign_root or CAMPAIGN_ROOTS[campaign]
    cap_root = capture_root or CAPTURE_ROOTS[campaign]
    panels = panel_definitions(cap_root / "capture_design.yaml")
    if panel not in panels:
        raise ValueError(f"Unknown panel {panel!r}; expected one of {list(panels)}")
    datasets = list(panels[panel])
    D = len(datasets)

    folds: dict[str, list[str]] = json.loads((c_root / "folds.json").read_text())
    all_ids = set().union(*map(set, folds.values()))

    tables = load_sequence_tables(encodings_dir)
    seq_tbl = pq.read_table(c_root / "sequences.parquet", columns=["transcript_id", "codons"])
    features_by_tid: dict[str, dict[str, np.ndarray]] = {}
    length_by_id: dict[str, int] = {}
    for tid, codons in zip(
        seq_tbl.column("transcript_id").to_pylist(),
        seq_tbl.column("codons").to_pylist(),
        strict=True,
    ):
        if tid not in all_ids:
            continue
        length_by_id[tid] = len(codons)
        features_by_tid[tid] = extract_canonical_footprint_features(codons, tables)

    if len(features_by_tid) != len(all_ids):
        raise ValueError(f"Sequence count {len(features_by_tid)} != fold union {len(all_ids)}")

    # Training-only QC table -> yield weights, rank weights, and best-QC anchor library
    qdf = pd.read_csv(c_root / "quality_scores.tsv", sep="\t")
    sub_q = qdf.loc[np.isclose(qdf["exposure"].to_numpy(dtype=np.float64), float(depth))].set_index("dataset")
    if not set(datasets) <= set(sub_q.index):
        raise ValueError(f"Missing datasets in {c_root / 'quality_scores.tsv'} for depth={depth}")

    yield_weights = compute_exposure_normalized_yield_weights(qdf, datasets, float(depth))
    rank_scores = sub_q.loc[datasets, "quality_rank_score"].to_numpy(dtype=np.float64)
    qc_depths = sub_q.loc[datasets, "depth"].to_numpy(dtype=np.float64)
    inv_rank = 1.0 / np.maximum(rank_scores, 1e-12)
    qc_rank_weights = inv_rank / inv_rank.sum()

    # Best-QC library: minimum quality_rank_score, tie-broken by largest training median depth
    order = sorted(range(D), key=lambda j: (float(rank_scores[j]), -float(qc_depths[j]), datasets[j]))
    best_qc_idx = int(order[0])

    exp_map = resolve_library_exposures(campaign, datasets, float(depth))
    lib_exposures = np.asarray([exp_map[n] for n in datasets], dtype=np.float64)

    counts_by_tid: dict[str, np.ndarray] = {
        tid: np.zeros((D, 2, L), dtype=np.float32) for tid, L in length_by_id.items()
    }
    for d_idx, dname in enumerate(datasets):
        p = resolve_count_parquet(cap_root, float(lib_exposures[d_idx]), dname)
        seen = 0
        for tid, rep1, rep2, _mean in iter_selected_source_triplets(p, all_ids, length_by_id):
            arr = counts_by_tid[tid]
            arr[d_idx, 0] = rep1
            arr[d_idx, 1] = rep2
            seen += 1
        if seen != len(all_ids):
            raise ValueError(f"Library {dname} had {seen} transcripts, expected {len(all_ids)}")

    return CellDatasetBundle(
        campaign=campaign,
        panel=panel,
        depth=float(depth),
        datasets=datasets,
        library_exposures=lib_exposures,
        yield_weights=yield_weights,
        qc_rank_weights=qc_rank_weights,
        best_qc_library_idx=best_qc_idx,
        best_qc_library_name=datasets[best_qc_idx],
        folds=folds,
        tables=tables,
        features_by_tid=features_by_tid,
        counts_by_tid=counts_by_tid,
    )


# ============================================================================
# Evaluator-only truth loading & per-gene metrics (never accessed by models)
# ============================================================================

def _list_col_offsets_values(col):
    if hasattr(col, "combine_chunks"):
        col = col.combine_chunks()
    return col.offsets.to_numpy(zero_copy_only=False), col.values.to_numpy(zero_copy_only=False)


def prepare_target_cache(target: np.ndarray) -> dict[str, Any]:
    y = mean_one(target)
    ay = y - y.mean()
    norm_y = float(np.linalg.norm(ay))
    yp = find_peaks(y, height=np.quantile(y, 0.9))[0]
    n10 = max(1, int(np.ceil(len(y) * 0.1)))
    ty_set = set(np.argsort(-y, kind="stable")[:n10].tolist())
    return {
        "y": y,
        "ay": ay,
        "norm_y": norm_y,
        "yp": yp,
        "n10": n10,
        "ty_set": ty_set,
    }


def compute_profile_metrics(pred: np.ndarray, tcache: dict[str, Any]) -> dict[str, float]:
    x = mean_one(pred)
    y = tcache["y"]
    ax = x - x.mean()
    denom = float(np.linalg.norm(ax)) * tcache["norm_y"]
    pcc = float(np.clip(ax @ tcache["ay"] / denom, -1.0, 1.0)) if denom > 1e-24 else np.nan
    rmse = float(np.sqrt(np.mean((x - y) ** 2)))
    xp = find_peaks(x, height=np.quantile(x, 0.9))[0]
    yp = tcache["yp"]
    hit = sum(bool(np.any(np.abs(xp - i) <= 2)) for i in yp)
    peak_rec = hit / len(yp) if len(yp) else np.nan
    n10 = tcache["n10"]
    tx = np.argsort(-x, kind="stable")[:n10]
    top10 = len(set(tx.tolist()) & tcache["ty_set"]) / n10
    return {
        "pcc": pcc,
        "rmse": rmse,
        "peak_rec": peak_rec,
        "top10_rec": top10,
    }


def load_evaluation_truth(
    campaign: str,
    campaign_root: Path | None = None,
    capture_root: Path | None = None,
) -> dict[str, dict[str, Any]]:
    c_root = campaign_root or CAMPAIGN_ROOTS[campaign]
    cap_root = capture_root or CAPTURE_ROOTS[campaign]
    tbl = pq.read_table(
        c_root / "evaluation_truth.parquet",
        columns=["transcript_id", "gene_id", "K", "q_bar", "profile_mask"],
    )
    tids = tbl.column("transcript_id").to_pylist()
    gids = tbl.column("gene_id").to_pylist()
    k_off, k_val = _list_col_offsets_values(tbl.column("K"))
    q_off, q_val = _list_col_offsets_values(tbl.column("q_bar"))
    m_off, m_val = _list_col_offsets_values(tbl.column("profile_mask"))
    k_val = np.asarray(k_val, dtype=np.float64)
    q_val = np.asarray(q_val, dtype=np.float64)
    m_val = np.asarray(m_val, dtype=bool)

    regime_map: dict[str, str] = {}
    bio_ref_path = cap_root / "biological_references.parquet"
    if bio_ref_path.exists():
        btbl = pq.read_table(bio_ref_path, columns=["transcript_id", "traffic_regime"])
        regime_map = dict(
            zip(
                btbl.column("transcript_id").to_pylist(),
                btbl.column("traffic_regime").to_pylist(),
                strict=True,
            )
        )
    else:
        meta_path = (
            ROOT
            / "results/ribounmix_realistic_tasep_reformulations_123_b32_seed42/analysis/biological_truth_metadata.csv"
        )
        if meta_path.exists():
            mdf = pd.read_csv(meta_path, usecols=["transcript_id", "traffic_regime"])
            regime_map = dict(zip(mdf["transcript_id"], mdf["traffic_regime"], strict=True))

    out: dict[str, dict[str, Any]] = {}
    for i, tid in enumerate(tids):
        mask = m_val[m_off[i]:m_off[i + 1]]
        K = k_val[k_off[i]:k_off[i + 1]][mask]
        q_bar = q_val[q_off[i]:q_off[i + 1]][mask]
        out[tid] = {
            "gene_id": gids[i],
            "mask": mask,
            "K": K,
            "q_bar": q_bar,
            "K_cache": prepare_target_cache(K),
            "q_cache": prepare_target_cache(q_bar),
            "traffic_regime": regime_map.get(tid, "unknown"),
        }
    return out


def evaluate_predictions_dict(
    campaign: str,
    panel: str,
    depth: float,
    method_family: str,
    readout_preds: dict[str, dict[str, np.ndarray]],
    scope_by_readout: dict[str, str],
    truth: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Evaluate a mapping ``{readout_name: {transcript_id: pred_1d}}`` on the 1,920 test genes."""
    rows: list[dict[str, Any]] = []
    test_tids = sorted(truth.keys())
    for readout, by_tid in readout_preds.items():
        if set(by_tid.keys()) != set(test_tids):
            missing = len(set(test_tids) - set(by_tid.keys()))
            raise ValueError(f"Readout {readout!r} missing {missing} test transcripts")
        scope = scope_by_readout[readout]
        for tid in test_tids:
            tinfo = truth[tid]
            pred = np.asarray(by_tid[tid], dtype=np.float64)
            if pred.shape[0] != tinfo["K"].shape[0]:
                pred = pred[tinfo["mask"]]
            mk = compute_profile_metrics(pred, tinfo["K_cache"])
            mq = compute_profile_metrics(pred, tinfo["q_cache"])
            rows.append({
                "campaign": campaign,
                "panel": panel,
                "depth": float(depth),
                "method_family": method_family,
                "readout": readout,
                "scope": scope,
                "transcript_id": tid,
                "gene_id": tinfo["gene_id"],
                "traffic_regime": tinfo["traffic_regime"],
                "pcc_L_K": mk["pcc"],
                "rmse_L_K": mk["rmse"],
                "peak_rec_L_K": mk["peak_rec"],
                "top10_rec_L_K": mk["top10_rec"],
                "pcc_L_qhat": mq["pcc"],
                "rmse_L_qhat": mq["rmse"],
                "peak_rec_L_qhat": mq["peak_rec"],
            })
    return pd.DataFrame(rows)


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    """Atomically save a PyTorch checkpoint so Slurm preemption cannot corrupt it."""
    import os

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def maybe_resume_training_state(
    *,
    tag: str,
    best_ckpt_path: Path,
    last_ckpt_path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    rng: np.random.Generator,
    device: torch.device,
    seed: int,
    resume: bool = True,
) -> tuple[int, float, int, int, list[dict[str, float]]]:
    """Resume training from ``last_ckpt_path`` (full state) or legacy ``best_ckpt_path``.

    Returns ``(start_epoch, best_val, best_epoch, stale_epochs, history)``.
    When resuming from a legacy ``best_*.pt`` that lacks optimizer/scheduler state,
    the saved best weights and ``best_val`` are preserved and training continues from
    ``best_epoch + 1`` with a fresh patience window, only overwriting ``best_*.pt``
    if validation loss strictly improves below ``best_val - 1e-6``.
    """
    if not resume:
        return 0, math.inf, -1, 0, []

    if last_ckpt_path.is_file():
        ck = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        if "optimizer_state" in ck:
            optimizer.load_state_dict(ck["optimizer_state"])
        if "scheduler_state" in ck and scheduler is not None:
            scheduler.load_state_dict(ck["scheduler_state"])
        if "rng_state" in ck:
            rng.bit_generator.state = ck["rng_state"]
        start_epoch = int(ck["epoch"]) + 1
        best_val = float(ck["best_val"])
        best_epoch = int(ck["best_epoch"])
        stale_epochs = int(ck["stale_epochs"])
        history = list(ck.get("history", []))
        print(
            f"[{tag} Resume:last] epoch={start_epoch} best_epoch={best_epoch} "
            f"best_val={best_val:.6f} stale={stale_epochs}",
            flush=True,
        )
        return start_epoch, best_val, best_epoch, stale_epochs, history

    if best_ckpt_path.is_file():
        ck = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        if "optimizer_state" in ck:
            optimizer.load_state_dict(ck["optimizer_state"])
        if "scheduler_state" in ck and scheduler is not None:
            scheduler.load_state_dict(ck["scheduler_state"])
        best_epoch = int(ck.get("epoch", 0))
        best_val = float(ck.get("val_loss", math.inf))
        start_epoch = best_epoch + 1
        history = list(ck.get("history", []))
        if "rng_state" in ck:
            rng.bit_generator.state = ck["rng_state"]
        else:
            # Advance RNG deterministically so resumed batches differ from epoch 0
            rng.bit_generator.state = np.random.default_rng(int(seed) + 10007 * start_epoch).bit_generator.state
        print(
            f"[{tag} Resume:best] epoch={start_epoch} best_epoch={best_epoch} "
            f"best_val={best_val:.6f} (preserved best checkpoint; continuing with fresh patience)",
            flush=True,
        )
        return start_epoch, best_val, best_epoch, 0, history

    return 0, math.inf, -1, 0, []
