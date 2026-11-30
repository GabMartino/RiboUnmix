#!/usr/bin/env python3
"""Read-only weak-spot audit of the saved RiboUnmix v2 TASEP campaigns; no training.

Run from the repository root:
  .venv/bin/python analyses/audit_ribounmix_weakspots.py

Only writes Docs/assets/ribounmix_weakspot_audit_20261101/. Every comparison is
paired by test gene (1,920 genes). Intervals are 1,000-resample gene bootstraps of
the median paired difference, conditional on the saved seed-42 fits; they say
nothing about training-seed variance. The report is rendered afterwards by
analyses/render_ribounmix_weakspot_audit.py.
"""
from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "Docs/assets/ribounmix_weakspot_audit_20261101"
CAMPAIGNS = {
    "delta0": "ribounmix_tasep_reformulations_123_b32_seed42",
    "composite": "ribounmix_realistic_tasep_reformulations_123_b32_seed42",
    "nb_fixed": "ribounmix_realistic_tasep_reformulations_123_nb_only_b32_seed42",
    "nb_learned": "ribounmix_realistic_tasep_reformulations_123_nb_only_learned_alpha_b32_seed42",
    "beta_coupled": "ribounmix_realistic_tasep_reformulations_123_nb_only_learned_alpha_beta_sweep_b32_seed42",
    "beta_decoupled": "ribounmix_realistic_tasep_reformulations_123_nb_only_learned_alpha_beta_sweep_decoupled_b32_seed42",
    "beta_dnso": "ribounmix_realistic_tasep_reformulations_123_nb_only_learned_alpha_beta_sweep_dnso_b32_seed42",
    "mixed_depth": "ribounmix_realistic_tasep_mixed_depth_quality_b32_seed42",
    "replica_imbalance": "ribounmix_realistic_tasep_replica_imbalance_quality_b32_seed42",
}
REALISTIC = [c for c in CAMPAIGNS if c != "delta0"]
BALANCED = ["delta0", "composite", "nb_fixed", "nb_learned"]
BETA_CAMPAIGNS = ["beta_coupled", "beta_decoupled", "beta_dnso"]
BETAS = ["0p1", "0p2", "0p4", "0p6", "0p8", "1p0"]
GAMMA_ARMS = ["predicted_gamma_score", "predicted_gamma_equal",
              "predicted_gamma_score_tau1", "predicted_gamma_score_tau3"]
# gamma arms trained with exactly the settings of the campaign's predicted_unity
# (alpha mode, loss, amplitude mode, selection metric); see experiment_manifest arm_overrides
MATCHED_UNITY = {"mixed_depth": {"predicted_gamma_score", "predicted_gamma_equal"},
                 "replica_imbalance": {"predicted_gamma_score"}}
METRICS = ["pcc_L_K", "spearman_L_K", "rmse_L_K", "local_peak_recall_L_K",
           "top10_site_recall_L_K", "pcc_L_qhat", "local_peak_recall_L_qhat",
           "pcc_L_reference_consensus", "rmse_log_gamma_centered", "nb_crossreplica"]
LOWER_IS_BETTER = {"rmse_L_K", "rmse_log_gamma_centered", "nb_crossreplica"}
N_GENES = 1920
N_BOOT = 1000
RNG = np.random.default_rng(42)
IDX = RNG.integers(0, N_GENES, size=(N_BOOT, N_GENES))
V2_FILES = ["Models/RiboUnmixLightningModule.py", "Models/RiboUnmix/RiboUnmix.py",
            "Models/RiboUnmix/amplitude.py", "Utils/ribounmix_quality.py",
            "Utils/ribounmix_data.py", "analyses/analyze_ribounmix_tasep_quality.py",
            "run_ribounmix_tasep_quality.py", "run_ribounmix_mixed_depth_quality.py",
            "run_ribounmix_experiments.py", "main_ribounmix_tasep.py"]
INPUTS: dict[str, str] = {}
OUTPUTS: list[Path] = []


def sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def note_input(path: Path) -> Path:
    INPUTS[str(path.relative_to(ROOT))] = sha256(path)
    return path


def write_csv(frame: pd.DataFrame, name: str) -> None:
    path = OUT / name
    frame.to_csv(path, index=False)
    OUTPUTS.append(path)


def write_json(payload, name: str) -> None:
    path = OUT / name
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    OUTPUTS.append(path)


def manifest(key: str) -> dict:
    return json.loads(note_input(RESULTS / CAMPAIGNS[key] / "experiment_manifest.json").read_text())


# ---------------------------------------------------------------- per-gene metrics
def load_metrics() -> dict[tuple[str, str, float], pd.DataFrame]:
    """Wide per-cell tables: index transcript_id (sorted), columns (metric, arm)."""
    cells = {}
    for key, name in CAMPAIGNS.items():
        path = note_input(RESULTS / name / "analysis/per_transcript_metrics.csv")
        header = pd.read_csv(path, nrows=0).columns
        frame = pd.read_csv(path, usecols=["panel", "depth", "arm", "transcript_id"] + [m for m in METRICS if m in header],
                            dtype={m: "float64" for m in METRICS})
        sizes = frame.groupby(["panel", "depth", "arm"]).transcript_id.agg(["size", "nunique"])
        if not ((sizes["size"] == N_GENES) & (sizes["nunique"] == N_GENES)).all():
            raise ValueError(f"{key}: a cell does not hold exactly {N_GENES} distinct genes")
        for (panel, depth), sub in frame.groupby(["panel", "depth"]):
            cells[(key, panel, float(depth))] = sub.pivot(index="transcript_id", columns="arm",
                                                          values=[m for m in METRICS if m in header]).sort_index()
        print(f"[metrics] {key}: {len(frame):,} rows, {len(sizes)} cells", flush=True)
    reference = next(iter(cells.values())).index
    if any(not w.index.equals(reference) for w in cells.values()):
        raise ValueError("Test-gene sets differ between campaigns")
    return cells


def arms_of(cells, key) -> list[str]:
    return sorted({a for (c, _, _), w in cells.items() if c == key for a in w.columns.get_level_values(1)})


def neural(arms):
    return [a for a in arms if not a.startswith("pool")]


def paired_stats(x: np.ndarray, y: np.ndarray, lower: bool) -> dict:
    diff = (y - x) if lower else (x - y)  # positive = first arm better
    boot = np.median(diff[IDX], axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(med_diff=float(np.median(diff)), lo=float(lo), hi=float(hi), win=float(np.mean(diff > 0)),
                tie=float(np.mean(diff == 0)), loss=float(np.mean(diff < 0)),
                med_arm=float(np.median(x)), med_ref=float(np.median(y)))


def comparisons(cells) -> pd.DataFrame:
    specs = []  # (family, campaign, arm, ref_campaign, ref_arm, matched, metrics)
    main = ["pcc_L_K", "local_peak_recall_L_K", "pcc_L_qhat"]
    for key in BALANCED:
        for arm in GAMMA_ARMS:
            specs.append(("gamma_vs_unity", key, arm, key, "predicted_unity", True, main))
        specs.append(("gamma_vs_unity", key, "normalized_gamma_equal", key, "normalized_unity", True, main))
        specs.append(("equal_vs_score", key, "predicted_gamma_equal", key, "predicted_gamma_score", True, ["pcc_L_K"]))
    for key in ("mixed_depth", "replica_imbalance"):
        for arm in neural(arms_of(cells, key)):
            if arm != "predicted_unity":
                specs.append(("gamma_vs_unity", key, arm, key, "predicted_unity", arm in MATCHED_UNITY[key], main))
    specs.append(("equal_vs_score", "mixed_depth", "predicted_gamma_equal", "mixed_depth", "predicted_gamma_score", True, ["pcc_L_K"]))
    specs.append(("equal_vs_score", "mixed_depth", "normalized_gamma_equal", "mixed_depth", "normalized_gamma_score", True, ["pcc_L_K"]))
    specs.append(("equal_vs_score", "replica_imbalance", "normalized_gamma_equal_beta0p4", "replica_imbalance",
                  "normalized_gamma_score_beta0p4", True, ["pcc_L_K"]))
    for key in BETA_CAMPAIGNS:
        for beta in BETAS:
            arm = f"predicted_gamma_score_beta{beta}"
            specs.append(("beta_vs_unity", key, arm, "nb_learned", "predicted_unity", False, ["pcc_L_K", "local_peak_recall_L_K"]))
            specs.append(("beta_vs_fixed_alpha", key, arm, "nb_fixed", "predicted_gamma_score", False,
                          ["pcc_L_K", "local_peak_recall_L_K"]))
    for key in CAMPAIGNS:
        for arm in neural(arms_of(cells, key)):
            specs.append(("vs_pool_equal", key, arm, key, "pool_equal", True, main))
            specs.append(("vs_pool_score", key, arm, key, "pool_score", True, ["pcc_L_K"]))
    for arm in GAMMA_ARMS + ["predicted_unity"]:
        metrics = ["pcc_L_K", "local_peak_recall_L_K"] + (["rmse_log_gamma_centered"] if arm != "predicted_unity" else [])
        specs.append(("nbonly_vs_composite", "nb_fixed", arm, "composite", arm, True, metrics))

    rows = []
    for family, key, arm, ref_key, ref_arm, matched, metrics in specs:
        for (c, panel, depth), wide in cells.items():
            if c != key or (ref_key, panel, depth) not in cells:
                continue
            ref = cells[(ref_key, panel, depth)]
            for metric in metrics:
                if (metric, arm) not in wide.columns or (metric, ref_arm) not in ref.columns:
                    continue
                stats = paired_stats(wide[(metric, arm)].to_numpy(), ref[(metric, ref_arm)].to_numpy(), metric in LOWER_IS_BETTER)
                rows.append(dict(family=family, campaign=key, arm=arm, ref_campaign=ref_key, ref_arm=ref_arm,
                                 matched=matched, panel=panel, depth=depth, metric=metric, **stats))
    frame = pd.DataFrame(rows)
    frame["sig"] = np.where(frame.lo > 0, "+", np.where(frame.hi < 0, "-", "0"))
    return frame


def cell_medians(cells) -> pd.DataFrame:
    rows = []
    for (key, panel, depth), wide in cells.items():
        med = wide.median()
        for arm in wide.columns.get_level_values(1).unique():
            row = dict(campaign=key, panel=panel, depth=depth, arm=arm)
            row.update({m: float(med[(m, arm)]) for m in wide.columns.get_level_values(0).unique() if (m, arm) in med.index})
            rows.append(row)
    return pd.DataFrame(rows)


def strata(cells) -> pd.DataFrame:
    meta = pd.read_csv(note_input(RESULTS / CAMPAIGNS["composite"] / "analysis/biological_truth_metadata.csv")).set_index("transcript_id")
    rows = []
    rng = np.random.default_rng(7)
    pairs = [("predicted_gamma_score", "predicted_unity"), ("predicted_gamma_score", "pool_equal"), ("predicted_unity", "pool_equal")]
    for (key, panel, depth), wide in cells.items():
        if key != "nb_fixed":
            continue
        labels = meta.reindex(wide.index)
        for arm, ref in pairs:
            diff = (wide[("pcc_L_K", arm)] - wide[("pcc_L_K", ref)]).to_numpy()
            for stratum in ("traffic_regime", "epi_quartile", "len_quartile"):
                for level, mask in labels.groupby(stratum).groups.items():
                    d = diff[wide.index.get_indexer(mask)]
                    boot = np.median(d[rng.integers(0, len(d), size=(N_BOOT, len(d)))], axis=1)
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    rows.append(dict(campaign=key, panel=panel, depth=depth, arm=arm, ref_arm=ref, stratum=stratum, level=level,
                                     n=len(d), med_diff=float(np.median(d)), lo=float(lo), hi=float(hi), win=float(np.mean(d > 0))))
    return pd.DataFrame(rows)


def depth_change(cells) -> pd.DataFrame:
    rows = []
    for key in ("composite", "nb_fixed", "nb_learned"):
        for panel in sorted({p for (c, p, _) in cells if c == key}):
            low, high = cells[(key, panel, 0.25)], cells[(key, panel, 20.0)]
            for arm in ("predicted_unity", "predicted_gamma_score", "predicted_gamma_equal", "pool_equal"):
                stats = paired_stats(high[("pcc_L_K", arm)].to_numpy(), low[("pcc_L_K", arm)].to_numpy(), False)
                rows.append(dict(campaign=key, panel=panel, arm=arm, **stats, frac_worse=stats["loss"]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- settings and selection
def run_settings() -> pd.DataFrame:
    rows = []
    for key in CAMPAIGNS:
        m = manifest(key)
        design = m["design"]
        overrides = design.get("arm_overrides", {})
        for task in m["tasks"]:
            if task.get("kind") != "training":
                continue
            run = Path(task["root"]).name
            run_dir = RESULTS / CAMPAIGNS[key] / "runs" / run
            arm = task["arm"]
            ov = overrides.get(arm, {})
            loss = {**design.get("loss", {}), **ov.get("loss", {})}
            default_amplitude = ("observed_mean_normalized" if arm.startswith("normalized")
                                 else "profiled_nb_per_replica" if arm.startswith("profiled") else "predicted")
            row = dict(campaign=key, run=run, panel=task["panel"], depth=float(task["depth"]), arm=arm, source="manifest",
                       alpha_mode=ov.get("alpha_mode", design.get("alpha_mode", "fixed")),
                       amplitude_mode=ov.get("amplitude_mode", default_amplitude),
                       reference_power_tau=ov.get("reference_power_tau", design.get("reference_power_tau")),
                       experiment_mode=loss.get("experiment_mode"), beta=loss.get("nb_mean_gradient_beta"),
                       cross_replica_scale_mode=ov.get("cross_replica_scale_mode", design.get("cross_replica_scale_mode", "raw_transfer")),
                       replica_exposure_offset=ov.get("replica_exposure_offset", design.get("replica_exposure_offset")),
                       raw_pcc_weight=loss.get("consensus_raw_pcc_weight"), vst_pcc_weight=loss.get("consensus_nb_vst_pcc_weight"))
            config_path = run_dir / "config.yaml"
            if config_path.exists():
                cfg = yaml.safe_load(note_input(config_path).read_text())
                v2, lc = cfg["model"]["v2"], cfg["loss"]
                weights = list(cfg["model"]["gamma_centering"]["reference"].get("explicit_weights", {}).values())
                row.update(source="config", alpha_mode=cfg["model"]["alpha_mode"], fixed_alpha=cfg["model"].get("fixed_alpha"),
                           amplitude_mode=v2.get("amplitude_mode"), correction_mode=v2.get("correction_mode"),
                           reference_gauge=v2.get("reference_gauge"), reference_power_tau=v2.get("reference_power_tau"),
                           reference_weights="equal" if weights and max(weights) - min(weights) < 1e-12 else "score",
                           experiment_mode=lc.get("experiment_mode"), beta=lc.get("nb_mean_gradient_beta"),
                           decouple=lc.get("decouple_nb_alpha_gradient", False), normalize=lc.get("normalize_nb_mean_gradient_weight", False),
                           shape_only=lc.get("shape_only_nb_mean_gradient", False), raw_pcc_weight=lc.get("consensus_raw_pcc_weight"),
                           vst_pcc_weight=lc.get("consensus_nb_vst_pcc_weight"), nb_sequence_reduction=lc.get("nb_sequence_reduction"),
                           weight_decay=cfg["optim"].get("weight_decay_bio"), patience=cfg["callbacks"].get("early_stopping_patience"),
                           max_epochs=cfg["trainer"].get("max_epochs"), selection_metric=cfg["callbacks"].get("selection_metric"),
                           cross_replica_scale_mode=v2.get("cross_replica_scale_mode", "raw_transfer"),
                           replica_exposure_offset=v2.get("replica_exposure_offset", "none"), support=cfg["v2_data"].get("support"),
                           ground_truth_latent=Path(str(cfg.get("synthetic_ground_truth", {}).get("latent_path"))).parent.name)
            log = run_dir / "logs/v2/metrics.csv"
            if log.exists():
                trace = pd.read_csv(note_input(log)).dropna(subset=["val_nb_crossreplica"]).groupby("epoch").val_nb_crossreplica.last()
                ordered = np.sort(trace.to_numpy())
                row.update(best_epoch=int(trace.idxmin()), epochs=int(trace.index.max()) + 1, best_val=float(ordered[0]),
                           second_best_gap_rel=float((ordered[1] - ordered[0]) / ordered[0]) if len(ordered) > 1 else np.nan)
            summary = run_dir / "predictions/training_summary.json"
            if summary.exists():
                selected = json.loads(note_input(summary).read_text()).get("selected_checkpoint", "")
                found = re.search(r"epoch=(\d+)", selected)
                row.update(selected_epoch=int(found.group(1)) if found else None)
            row["n_best_checkpoint_files"] = len(list((run_dir / "checkpoints").glob("best-epoch=*.ckpt"))) if run_dir.exists() else 0
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame["selected_is_val_minimum"] = np.where(frame.selected_epoch.notna() & frame.best_epoch.notna(),
                                                frame.selected_epoch == frame.best_epoch, np.nan)
    return frame


# ---------------------------------------------------------------- provenance and claim checks
def git_tracked(path: str) -> bool:
    return subprocess.run(["git", "ls-files", "--error-unmatch", path], cwd=ROOT, capture_output=True).returncode == 0


def text_hits(pattern: str, paths) -> list[str]:
    regex = re.compile(pattern)
    hits = []
    for path in paths:
        try:
            for number, line in enumerate(path.read_text(errors="ignore").splitlines(), 1):
                if regex.search(line):
                    hits.append(f"{path.relative_to(ROOT)}:{number}")
        except (OSError, UnicodeDecodeError):
            continue
    return hits


def provenance(cells) -> dict:
    campaigns = []
    for key, name in CAMPAIGNS.items():
        m = manifest(key)
        quality = RESULTS / name / "quality_scores.tsv"
        prepared = m.get("prepared_sha256", {}).get("quality_scores.tsv")
        code = m.get("code_sha256_at_preparation", {})
        changed = sorted(p for p, h in code.items() if sha256(ROOT / p) != h)
        runs = RESULTS / name / "runs"
        executed = [json.loads(p.read_text()).get("code_sha256_at_execution", {}) for p in runs.glob("*/execution_status.json")]
        executed = [e for e in executed if e]
        # files whose hash at run time differs from the hash the manifest records for preparation
        manifest_vs_execution = sorted({p for e in executed for p, h in e.items() if code.get(p) != h})
        campaigns.append(dict(
            campaign=key, study_id=m["study_id"], created_at=m["created_at"], tasks=len(m["tasks"]),
            training_tasks=sum(t.get("kind") == "training" for t in m["tasks"]), fold_counts=m["fold_counts"],
            arms=m["design"]["arms"], depths=m["design"]["depths"],
            schedules={k: v["name"] for k, v in m["design"].get("mixed_depth_schedules", {}).items()},
            has_unity_arm="predicted_unity" in m["design"]["arms"],
            quality_scores_changed_after_preparation=(prepared is not None and prepared != sha256(quality)),
            code_files_hashed=len(code), code_files_changed=changed,
            manifest_mtime=datetime.fromtimestamp((RESULTS / name / "experiment_manifest.json").stat().st_mtime).isoformat(timespec="seconds"),
            runs_with_execution_hashes=len(executed), manifest_vs_execution_differs=manifest_vs_execution,
            local_run_configs=len(list(runs.glob("*/config.yaml"))), local_run_logs=len(list(runs.glob("*/logs/v2/metrics.csv")))))
    own = {Path(__file__).resolve(), (ROOT / "analyses/render_ribounmix_weakspot_audit.py").resolve()}
    py_files = [p for p in ROOT.rglob("*.py") if ".venv" not in p.parts and ".git" not in p.parts and p.resolve() not in own]
    assets = [p for p in (ROOT / "Docs/assets").rglob("*")
              if p.is_file() and p.suffix in {".csv", ".json", ".py", ".txt"} and OUT not in p.parents]
    analysis_tables = [p for p in RESULTS.glob("*/analysis/*.csv") if p.name != "per_transcript_metrics.csv"]
    all_arms = sorted({a for w in cells.values() for a in w.columns.get_level_values(1)})
    renderer = ROOT / "analyses/analyze_and_render_realistic_tasep_results.py"

    design = json.loads(note_input(ROOT / "Datasets/Synthetic_realistic_tasep_capture_replica_imbalance_data/replica_imbalance_summary.json").read_text())["exposure_20"]
    measured = pd.read_csv(RESULTS / CAMPAIGNS["replica_imbalance"] / "quality_scores.tsv", sep="\t")
    measured = measured[measured.exposure == 20.0].set_index("dataset")
    kappa = []
    for dataset, spec in design.items():
        if "_capture_" not in dataset:
            continue
        k = spec["target_global_replica_kappa"]
        kappa.append(dict(library=dataset.replace("artificial_tasep_", ""), designed_kappa=k, deeper_replica=spec["deeper_replica"],
                          designed_rep2_over_rep1=k if spec["deeper_replica"] == 2 else 1 / k,
                          measured_rep2_over_rep1=float(measured.loc[dataset, "replica_depth_ratio_rep2_over_rep1"])))

    shares = {}
    for depth in ("0p25", "2", "20"):
        cfg = yaml.safe_load((RESULTS / CAMPAIGNS["nb_fixed"] / f"runs/v2_tasep_all_sixteen_{depth}_per_codon_predicted_gamma_score_seed42/config.yaml").read_text())
        weights = cfg["model"]["gamma_centering"]["reference"]["explicit_weights"]
        shares[depth] = {panel: sum(v for k, v in weights.items() if panel in k)
                         for panel in ("proposal1", "proposal2", "proposal3", "proposal4")}
        shares[depth]["max_over_min"] = max(weights.values()) / min(weights.values())

    last_commit = subprocess.run(["git", "log", "-1", "--format=%h %cI", "--", V2_FILES[0]], cwd=ROOT,
                                 capture_output=True, text=True).stdout.strip()
    # the balanced realistic campaigns share one count realization, so their pooled baselines must agree per gene
    same_counts = ["composite", "nb_fixed", "nb_learned"] + BETA_CAMPAIGNS
    pool_gap = max(float(np.max(np.abs(cells[(k, p, d)][(m, "pool_equal")].to_numpy()
                                       - cells[(same_counts[0], p, d)][(m, "pool_equal")].to_numpy())))
                   for (k, p, d) in cells if k in same_counts for m in ("pcc_L_K", "local_peak_recall_L_K"))
    return dict(
        campaigns=campaigns,
        v2_files_git_tracked={p: git_tracked(p) for p in V2_FILES},
        v2_model_last_commit=last_commit,
        pool_equal_max_abs_gene_difference_across_balanced=pool_gap,
        cells_per_campaign={k: sum(1 for (c, _, _), w in cells.items() if c == k for _ in w.columns.get_level_values(1).unique())
                            for k in CAMPAIGNS},
        eb_literal_lines=text_hits(r"0\.9112", [renderer]),
        eb_estimator_functions=text_hits(r"def\s+\w*(bayes|_eb\b|eb_post)", py_files),
        pool_score_01_hits=text_hits(r"pool_score_01", py_files + assets + analysis_tables),
        pool_score_01_arm_in_outputs=any(a.startswith("pool_score_01") for a in all_arms),
        replica_kappa=kappa, reference_weight_shares_all16=shares)


def scope_ab() -> pd.DataFrame:
    frame = pd.read_csv(note_input(ROOT / "Docs/assets/ribounmix_scope_ab_postprocessing/summary_scope_ab_readouts.csv"))
    frame = frame[(frame.campaign == "fixed") & (frame.depth == 20)].copy()
    frame["precision"] = frame.peaks_hit_total / frame.peaks_pred_total
    frame["recall_total"] = frame.peaks_hit_total / frame.peaks_true_total
    return frame


def main() -> None:
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    cells = load_metrics()
    write_csv(cell_medians(cells), "cell_medians.csv")
    print("[paired] computing gene-bootstrap comparisons", flush=True)
    write_csv(comparisons(cells), "paired_comparisons.csv")
    write_csv(strata(cells), "strata_nb_fixed.csv")
    write_csv(depth_change(cells), "depth_change.csv")
    write_csv(run_settings(), "run_settings.csv")
    write_csv(scope_ab(), "scope_ab_depth20.csv")
    write_json(provenance(cells), "provenance.json")
    write_json(dict(
        created_at=datetime.now(timezone.utc).isoformat(), command="analyses/audit_ribounmix_weakspots.py",
        bootstrap=dict(resamples=N_BOOT, unit="test gene", seed=42, statistic="median paired difference"),
        software=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__),
        seconds=round(time.monotonic() - started, 1), inputs=INPUTS,
        outputs={str(p.relative_to(ROOT)): sha256(p) for p in OUTPUTS}), "computation_manifest.json")
    print(json.dumps(dict(status="completed", seconds=round(time.monotonic() - started, 1), inputs=len(INPUTS),
                          outputs=len(OUTPUTS), asset_dir=str(OUT.relative_to(ROOT))), indent=2))


if __name__ == "__main__":
    main()
