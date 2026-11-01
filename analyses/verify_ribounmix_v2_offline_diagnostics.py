#!/usr/bin/env python3
"""Independent output audit; reads the diagnostics and never modifies its evidence.

Usage: .venv/bin/python analyses/verify_ribounmix_v2_offline_diagnostics.py OUTPUT
Checks all provenance hashes, transcript/pair counts and aggregation. Reconstructs
a deterministic subset of neural readouts with amplitude * L * gamma (the main
analysis uses exp(log_amplitude + log_shape)), then checks the exported metrics.
"""
from __future__ import annotations

import hashlib
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify(out: Path) -> dict:
    manifest = json.loads((out / "provenance_manifest.json").read_text())
    for item in manifest["input_artifacts"]:
        assert digest(ROOT / item["path"]) == item["sha256"] == item["sha256_after"], item["path"]
    for item in manifest["outputs"]:
        assert digest(ROOT / item["path"]) == item["sha256"], item["path"]
    cohort = pd.read_csv(out / "cohort_and_masks.csv")
    assert len(cohort) == cohort.gene_id.nunique() == cohort.transcript_id.nunique() == 1920
    frame = pd.read_parquet(out / "per_transcript_recovery.parquet")
    keys = ["panel", "source", "arm", "weighting", "readout", "target"]
    assert not frame.duplicated(keys + ["transcript_id"]).any()
    assert (frame.groupby(keys).transcript_id.nunique() == 1920).all()
    assert frame.transcript_id.isin(cohort.transcript_id).all()
    summary = pd.read_csv(out / "recovery_summary.csv")
    for metric in ("pcc", "spearman", "rmse", "top10_site_recall", "local_peak_recall"):
        empirical = frame.groupby(keys)[metric].agg(["median", "mean", "count"])
        saved = summary[summary.metric == metric].set_index(keys).reindex(empirical.index)
        np.testing.assert_allclose(empirical["median"], saved["median"], atol=2e-14, equal_nan=True)
        np.testing.assert_allclose(empirical["mean"], saved["mean"], atol=2e-14, equal_nan=True)
        np.testing.assert_array_equal(empirical["count"], saved.n_valid)
    paired = pd.read_csv(out / "paired_recovery_differences.csv")
    assert ((paired.n_paired + paired.n_undefined_pairs) == 1920).all()
    assert (paired.ci_low <= paired.ci_high).all()
    genes = pd.read_parquet(out / "transcript_contrast_summary.parquet")
    pair_count = 0
    for path in sorted((out / "pairwise_contrasts").glob("*.parquet")):
        pairs = pd.read_parquet(path)
        pair_count += len(pairs)
        assert not pairs.duplicated(["transcript_id", "dataset_d", "dataset_e"]).any()
        assert pairs.transcript_id.nunique() == 1920
        datasets = set(pairs.dataset_d) | set(pairs.dataset_e)
        assert len(pairs) == 1920 * len(datasets)*(len(datasets)-1)//2
        direct = pairs.groupby("transcript_id")[["log_rmse", "pcc", "zero_log_rmse"]].mean().sort_index()
        saved = genes[(genes.task_id == pairs.task_id.iloc[0]) & (genes.stratum == "all")].set_index("transcript_id").reindex(direct.index)
        np.testing.assert_allclose(direct, saved[direct.columns], atol=1e-14, equal_nan=True)
        if pairs.arm.iloc[0] == "predicted_unity":
            assert pairs.pcc.isna().all()
            np.testing.assert_array_equal(pairs.log_rmse, pairs.zero_log_rmse)
    snapshot_path = next(ROOT / a["path"] for a in manifest["input_artifacts"] if a["role"] == "immutable availability inventory").parent
    campaign = json.loads((snapshot_path / "experiment_manifest.json").read_text())
    folds = json.loads((snapshot_path / "folds.json").read_text())
    assert {key: len(value) for key, value in folds.items()} == campaign["fold_counts"]
    for path in out.glob("*_nb.parquet"):
        losses = pd.read_parquet(path)
        numeric = losses.select_dtypes(include=["number"])
        assert np.isfinite(numeric.to_numpy()).all(), path
    from run_synthetic_tasep_capture_bias import count_seed
    generator_design = yaml.safe_load((ROOT / "Datasets/Synthetic_tasep_capture_data/design.yaml").read_text())
    capture_design = yaml.safe_load((snapshot_path / "capture_design.yaml").read_text())
    names = next(t["datasets"] for t in campaign["tasks"] if t["panel"] == "all_sixteen")
    addresses = [count_seed(generator_design, name, capture_design["strength"], 20., tid, replica)
                 for tid in folds["test"] for name in names for replica in (0, 1)]
    assert len(addresses) == len(set(addresses)) == 1920*16*2
    truths = {r["transcript_id"]: r for r in pq.read_table(snapshot_path / "evaluation_truth.parquet").to_pylist()}
    ids = sorted(truths)[::192]  # 10 fixed, evenly spaced transcripts, no truth-based selection.
    max_pcc, max_rmse = 0., 0.
    arms_checked = 0
    for artifact in manifest["artifact_recovery"]["tasks"]:
        if not artifact["available"] or not artifact["arm"].startswith("predicted_gamma"):
            continue
        task = next(t for t in campaign["tasks"] if t["task_id"] == artifact["task_id"])
        raw = pq.read_table(snapshot_path / artifact["artifact"], filters=[("transcript_id", "in", ids)]).to_pylist()
        selected = frame[(frame.arm == artifact["arm"]) & (frame.panel == artifact["panel"])
                         & (frame.source == "fitted") & (frame.weighting == "native")].set_index(["transcript_id", "readout", "target"])
        for tid in ids:
            truth = truths[tid]
            mask = np.asarray(truth["profile_mask"], bool)
            by_dataset = {r["dataset_id"]: r for r in raw if r["transcript_id"] == tid}
            cells = [by_dataset[campaign["encoding"][name]] for name in task["datasets"]]
            weights = np.array([task["reference_weights"][name] for name in task["datasets"]])
            means = np.stack([c["amplitude"] * np.asarray(c["L_bio"])[mask] * np.asarray(c["gamma"])[mask] for c in cells])
            shapes = means/means.mean(axis=1, keepdims=True)
            # Separate expressions from the implementation under test.
            profiles = {"A_raw": np.sum(weights[:, None]*means, axis=0),
                        "A_shape": np.sum(weights[:, None]*shapes, axis=0),
                        "G": np.prod(shapes ** weights[:, None], axis=0)}
            for method, profile in profiles.items():
                profile = profile/profile.mean()
                for target in ("K", "q_bar"):
                    value = np.asarray(truth[target])[mask]
                    value = value/value.mean()
                    saved = selected.loc[(tid, method, target)]
                    pcc = np.corrcoef(profile, value)[0, 1]
                    rmse = np.sqrt(np.mean((profile-value)**2))
                    max_pcc = max(max_pcc, abs(pcc-saved.pcc))
                    max_rmse = max(max_rmse, abs(rmse-saved.rmse))
        arms_checked += 1
    assert max_pcc < 2e-6 and max_rmse < 2e-6
    return {"passed": True, "hashed_inputs": len(manifest["input_artifacts"]), "hashed_outputs": len(manifest["outputs"]),
            "test_genes": len(cohort), "recovery_rows": len(frame), "pairwise_rows": pair_count,
            "independent_readout_models": arms_checked, "independent_transcripts_per_model": len(ids),
            "distinct_count_rng_addresses": len(set(addresses)),
            "independent_max_pcc_error": max_pcc, "independent_max_shape_rmse_error": max_rmse}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--record", action="store_true", help="Record this successful audit and its code hash in the working diagnostics")
    args = parser.parse_args()
    out = args.output.resolve()
    started, clock = datetime.now(timezone.utc).isoformat(), time.monotonic()
    script = Path(__file__).resolve()
    before = digest(script)
    result = verify(out)
    if args.record:
        manifest_path = out / "provenance_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("verification_run"):
            raise FileExistsError("Verification already recorded; omit --record for a read-only check")
        metadata = {"started_at": started, "runtime_seconds": time.monotonic()-clock, "exit_status": 0,
                    "command": shlex.join([str(Path(sys.executable).relative_to(ROOT)), *sys.argv]),
                    "script_sha256": before, "result": result}
        assert digest(script) == before
        (out / "verification.json").write_text(json.dumps(metadata, indent=2) + "\n")
        command = ("OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python "
                   "analyses/verify_ribounmix_v2_offline_diagnostics.py "
                   "analyses/artifacts/synthetic/ribounmix_v2_offline_diagnostics_rerun --record")
        rerun = out / "rerun.sh"
        rerun.write_text(rerun.read_text() + command + "\n")
        report = out / "report.md"
        report.write_text(report.read_text() + "\n## Independent output verification\n\n"
                          f"The independent audit passed for {result['recovery_rows']:,} recovery rows and {result['pairwise_rows']:,} transcript–pair rows. "
                          "It checked every declared input/output hash, complete gene/pair membership, all saved summary statistics, finite losses, "
                          "transcript-level contrast aggregation, unity's undefined correlations, and uniqueness of all 61,440 count RNG addresses. "
                          "A separate product-based reconstruction on ten deterministic transcripts per learned model agrees with primary metrics to "
                          f"{result['independent_max_pcc_error']:.3g} for Pearson and {result['independent_max_shape_rmse_error']:.3g} for shape RMSE. "
                          "See verification.json. Complete reproduction also runs:\n\n```bash\n" + command + "\n```\n")
        manifest["verification_run"] = metadata
        manifest["input_artifacts"].append({"path": str(script.relative_to(ROOT)), "role": "independent output audit",
                                             "sha256": before, "sha256_after": digest(script), "bytes": script.stat().st_size,
                                             "recorded_sha256": None, "recorded_hash_matches": None})
        manifest["outputs"] = [{"path": str(path.relative_to(ROOT)), "sha256": digest(path)}
                               for path in sorted(out.rglob("*")) if path.is_file() and path != manifest_path]
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
