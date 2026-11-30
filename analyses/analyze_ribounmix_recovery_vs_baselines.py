#!/usr/bin/env python3
"""Is RiboUnmix v2 better than pooling and gamma=1 at recovering the simulated biology? Read-only.

Run from the repository root:
  .venv/bin/python analyses/analyze_ribounmix_recovery_vs_baselines.py

Only writes Docs/assets/ribounmix_recovery_vs_baselines_20261109/. All comparisons are
paired by test gene (1,920 genes); intervals are 1,000-resample gene bootstraps conditional on
the saved seed-42 fits. The report is rendered by
analyses/render_ribounmix_recovery_vs_baselines.py.
"""
from __future__ import annotations

import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "Docs/assets/ribounmix_recovery_vs_baselines_20261109"
CAMPAIGNS = {
    "nb_fixed": "ribounmix_realistic_tasep_reformulations_123_nb_only_b32_seed42",
    "nb_learned": "ribounmix_realistic_tasep_reformulations_123_nb_only_learned_alpha_b32_seed42",
    "beta_dnso": "ribounmix_realistic_tasep_reformulations_123_nb_only_learned_alpha_beta_sweep_dnso_b32_seed42",
    "composite": "ribounmix_realistic_tasep_reformulations_123_b32_seed42",
    "mixed_depth": "ribounmix_realistic_tasep_mixed_depth_quality_b32_seed42",
    "replica_imbalance": "ribounmix_realistic_tasep_replica_imbalance_quality_b32_seed42",
}
# (key, campaign, arm, gamma=1 campaign, gamma=1 arm, gamma=1 matched on alpha/loss/amplitude/selection)
MODELS = [
    ("bal_fixed", "nb_fixed", "predicted_gamma_score", "nb_fixed", "predicted_unity", True),
    ("bal_v1amp", "nb_learned", "normalized_gamma_equal", "nb_learned", "normalized_unity", True),
    ("bal_dnso", "beta_dnso", "predicted_gamma_score_beta0p4", "nb_learned", "predicted_unity", False),
    ("mix_prod", "mixed_depth", "normalized_gamma_score_beta0p4", "mixed_depth", "predicted_unity", False),
    ("mix_simple", "mixed_depth", "predicted_gamma_equal", "mixed_depth", "predicted_unity", True),
    ("imb_prod", "replica_imbalance", "normalized_gamma_score_beta0p4", "replica_imbalance", "predicted_unity", False),
    ("imb_simple", "replica_imbalance", "predicted_gamma_score", "replica_imbalance", "predicted_unity", True),
]
# every gamma arm that has a gamma=1 run trained with identical settings
MATCHED = ([(c, a, "predicted_unity") for c in ("nb_fixed", "nb_learned", "composite")
            for a in ("predicted_gamma_score", "predicted_gamma_equal", "predicted_gamma_score_tau1", "predicted_gamma_score_tau3")]
           + [(c, "normalized_gamma_equal", "normalized_unity") for c in ("nb_fixed", "nb_learned", "composite")]
           + [("mixed_depth", a, "predicted_unity") for a in ("predicted_gamma_score", "predicted_gamma_equal")]
           + [("replica_imbalance", "predicted_gamma_score", "predicted_unity")])
METRICS = ["pcc_L_K", "spearman_L_K", "rmse_L_K", "local_peak_recall_L_K", "top10_site_recall_L_K", "pcc_L_qhat"]
LOWER_IS_BETTER = {"rmse_L_K"}
REGIMES = ["dilute", "moderate_traffic", "high_queueing"]
N_GENES, N_BOOT = 1920, 1000
RNG = np.random.default_rng(42)
IDX = RNG.integers(0, N_GENES, size=(N_BOOT, N_GENES))
SHARES = np.round(np.linspace(0.0, 1.0, 401), 4)
INPUTS: dict[str, str] = {}
OUTPUTS: list[Path] = []


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def note(path: Path) -> Path:
    INPUTS[str(path.relative_to(ROOT))] = sha256(path)
    return path


def save(frame: pd.DataFrame, name: str) -> None:
    path = OUT / name
    frame.to_csv(path, index=False)
    OUTPUTS.append(path)


def load_cells() -> dict[tuple[str, str, float], pd.DataFrame]:
    """Wide per-cell tables indexed by sorted transcript_id, columns (metric, arm)."""
    cells = {}
    for key, name in CAMPAIGNS.items():
        path = note(RESULTS / name / "analysis/per_transcript_metrics.csv")
        frame = pd.read_csv(path, usecols=["panel", "depth", "arm", "transcript_id"] + METRICS,
                            dtype={m: "float64" for m in METRICS})
        sizes = frame.groupby(["panel", "depth", "arm"]).transcript_id.agg(["size", "nunique"])
        if not ((sizes["size"] == N_GENES) & (sizes["nunique"] == N_GENES)).all():
            raise ValueError(f"{key}: a cell does not hold exactly {N_GENES} genes")
        for (panel, depth), sub in frame.groupby(["panel", "depth"]):
            cells[(key, panel, float(depth))] = sub.pivot(index="transcript_id", columns="arm", values=METRICS).sort_index()
        print(f"[load] {key}: {len(frame):,} rows", flush=True)
    first = next(iter(cells.values())).index
    if any(not w.index.equals(first) for w in cells.values()):
        raise ValueError("Test-gene sets differ between campaigns")
    return cells


def gene_table(index: pd.Index) -> pd.DataFrame:
    meta = pd.read_csv(note(RESULTS / CAMPAIGNS["composite"] / "analysis/biological_truth_metadata.csv")).set_index("transcript_id")
    meta = meta.reindex(index)
    if meta.traffic_regime.isna().any():
        raise ValueError("Missing traffic labels for some test genes")
    return meta


def diff(model: pd.Series, ref: pd.Series, metric: str) -> np.ndarray:
    d = (model - ref).to_numpy()
    return -d if metric in LOWER_IS_BETTER else d


def boot_stats(d: np.ndarray, idx: np.ndarray) -> dict:
    med, mean = np.median(d[idx], axis=1), np.mean(d[idx], axis=1)
    return dict(med_diff=float(np.median(d)), lo=float(np.percentile(med, 2.5)), hi=float(np.percentile(med, 97.5)),
                mean_diff=float(np.mean(d)), mean_lo=float(np.percentile(mean, 2.5)), mean_hi=float(np.percentile(mean, 97.5)),
                win=float(np.mean(d > 0)), tie=float(np.mean(d == 0)), loss=float(np.mean(d < 0)))


def references(cells, campaign, unity_campaign, unity_arm, panel, depth):
    here = cells[(campaign, panel, depth)]
    return {"pool_equal": here, "pool_score": here, "unity": cells[(unity_campaign, panel, depth)]}, \
           {"pool_equal": "pool_equal", "pool_score": "pool_score", "unity": unity_arm}


def cell_verdicts(cells) -> pd.DataFrame:
    rows = []
    for key, campaign, arm, ucamp, uarm, matched in MODELS:
        for (c, panel, depth), wide in cells.items():
            if c != campaign:
                continue
            tables, arms = references(cells, campaign, ucamp, uarm, panel, depth)
            for ref, table in tables.items():
                for metric in METRICS:
                    d = diff(wide[(metric, arm)], table[(metric, arms[ref])], metric)
                    rows.append(dict(model=key, campaign=campaign, arm=arm, ref=ref, ref_arm=arms[ref], matched=matched if ref == "unity" else True,
                                     panel=panel, depth=depth, metric=metric, med_model=float(wide[(metric, arm)].median()),
                                     med_ref=float(table[(metric, arms[ref])].median()), **boot_stats(d, IDX)))
    frame = pd.DataFrame(rows)
    frame["sig"] = np.where(frame.lo > 0, "+", np.where(frame.hi < 0, "-", "0"))
    return frame


def weighted_median(sorted_values: np.ndarray, sorted_weights: np.ndarray) -> float:
    cum = np.cumsum(sorted_weights)
    return float(sorted_values[np.searchsorted(cum, 0.5 * cum[-1])])


def regime_tables(cells, genes: pd.DataFrame):
    """Per-regime paired differences, the 3-regime macro view, and the queued-gene share needed to break even."""
    regime = genes.traffic_regime.to_numpy()
    groups = {r: np.flatnonzero(regime == r) for r in REGIMES}
    rng = np.random.default_rng(11)
    boot_idx = {r: rng.integers(0, len(g), size=(N_BOOT, len(g))) for r, g in groups.items()}
    hq = regime == "high_queueing"
    rows, curves = [], []
    for key, campaign, arm, ucamp, uarm, matched in MODELS:
        for (c, panel, depth), wide in cells.items():
            if c != campaign:
                continue
            tables, arms = references(cells, campaign, ucamp, uarm, panel, depth)
            for ref, table in tables.items():
                model_v = wide[("pcc_L_K", arm)].to_numpy()
                ref_v = table[("pcc_L_K", arms[ref])].to_numpy()
                d = model_v - ref_v
                per = {}
                for r, g in groups.items():
                    b = np.median(d[g][boot_idx[r]], axis=1)
                    per[r] = dict(n=len(g), med_model=float(np.median(model_v[g])), med_ref=float(np.median(ref_v[g])),
                                  med_diff=float(np.median(d[g])), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)),
                                  win=float(np.mean(d[g] > 0)))
                    rows.append(dict(model=key, ref=ref, panel=panel, depth=depth, view=r, **per[r]))
                # Gemini-style macro: mean over regimes of each arm's own median
                macro_model = np.mean([per[r]["med_model"] for r in REGIMES])
                macro_ref = np.mean([per[r]["med_ref"] for r in REGIMES])
                # paired view: each regime weighs 1/3; resample within regimes
                order = np.argsort(d)
                w = np.zeros(N_GENES)
                for r, g in groups.items():
                    w[g] = 1.0 / (3 * len(g))
                paired_macro = weighted_median(d[order], w[order])
                boots = []
                for b in range(200):
                    pick = np.concatenate([groups[r][boot_idx[r][b]] for r in REGIMES])
                    pw = np.concatenate([np.full(len(groups[r]), 1.0 / (3 * len(groups[r]))) for r in REGIMES])
                    o = np.argsort(d[pick])
                    boots.append(weighted_median(d[pick][o], pw[o]))
                rows.append(dict(model=key, ref=ref, panel=panel, depth=depth, view="macro", n=N_GENES, med_model=macro_model,
                                 med_ref=macro_ref, med_diff=paired_macro, lo=float(np.percentile(boots, 2.5)),
                                 hi=float(np.percentile(boots, 97.5)), win=np.nan))
                micro = np.median(d)
                rows.append(dict(model=key, ref=ref, panel=panel, depth=depth, view="micro", n=N_GENES,
                                 med_model=float(np.median(model_v)), med_ref=float(np.median(ref_v)), med_diff=float(micro),
                                 lo=float(np.percentile(np.median(d[IDX], axis=1), 2.5)),
                                 hi=float(np.percentile(np.median(d[IDX], axis=1), 97.5)), win=float(np.mean(d > 0))))
                # weighted median of the paired difference as the queued-gene share f varies
                ds, hs = d[order], hq[order]
                cum_h, cum_o = np.cumsum(hs), np.cumsum(~hs)
                n_h, n_o = hs.sum(), (~hs).sum()
                meds = []
                for f in SHARES:
                    cum = f * cum_h / n_h + (1 - f) * cum_o / n_o
                    meds.append(float(ds[np.searchsorted(cum, 0.5)]))
                meds = np.array(meds)
                above = np.flatnonzero(meds >= 0)
                f_star = 0.0 if meds[0] >= 0 else (float(SHARES[above[0]]) if len(above) else np.nan)
                curves.append(dict(model=key, ref=ref, panel=panel, depth=depth, f_star=f_star,
                                   delta_f0=meds[0], delta_sim=float(np.median(d)), delta_third=float(meds[np.argmin(np.abs(SHARES - 1 / 3))]),
                                   delta_f1=meds[-1], sim_share=float(hq.mean()), curve=json.dumps([round(v, 5) for v in meds[::8]])))
    return pd.DataFrame(rows), pd.DataFrame(curves)


def captured_depth() -> pd.DataFrame:
    """Total captured reads per codon per gene (sum over a panel's libraries and both replicates)."""
    rows = []
    for key in ("nb_fixed", "mixed_depth", "replica_imbalance"):
        q = pd.read_csv(note(RESULTS / CAMPAIGNS[key] / "quality_scores.tsv"), sep="\t")
        manifest = json.loads(note(RESULTS / CAMPAIGNS[key] / "experiment_manifest.json").read_text())
        panels = {t["panel"]: t["datasets"] for t in manifest["tasks"]}
        for depth, sub in q.groupby("exposure"):
            per = sub.set_index("dataset").depth
            for panel, datasets in panels.items():
                rows.append(dict(campaign=key, panel=panel, depth=float(depth), libraries=len(datasets),
                                 captured_per_codon=float(2 * per.reindex(datasets).sum())))
    return pd.DataFrame(rows)


def depth_curves(cells, genes, cap: pd.DataFrame) -> pd.DataFrame:
    """Paired median difference against pool_equal by captured depth, overall and per regime."""
    regime = genes.traffic_regime.to_numpy()
    rows = []
    cap_key = {"nb_fixed": "nb_fixed", "nb_learned": "nb_fixed", "beta_dnso": "nb_fixed",
               "mixed_depth": "mixed_depth", "replica_imbalance": "replica_imbalance"}
    capi = cap.set_index(["campaign", "panel", "depth"]).captured_per_codon
    for key, campaign, arm, *_ in MODELS:
        for (c, panel, depth), wide in cells.items():
            if c != campaign:
                continue
            d = (wide[("pcc_L_K", arm)] - wide[("pcc_L_K", "pool_equal")]).to_numpy()
            x = float(capi.loc[(cap_key[campaign], panel, depth)])
            for view in ["all"] + REGIMES:
                m = np.ones(N_GENES, bool) if view == "all" else regime == view
                rows.append(dict(model=key, panel=panel, depth=depth, captured_per_codon=x, view=view,
                                 med_diff=float(np.median(d[m])), win=float(np.mean(d[m] > 0))))
    frame = pd.DataFrame(rows)
    return frame


def crossings(curves: pd.DataFrame) -> pd.DataFrame:
    """Captured depth at which the model's paired median advantage over pool_equal reaches 0 (log interpolation)."""
    rows = []
    for (model, panel, view), sub in curves[~curves.model.str.startswith("mix_")].groupby(["model", "panel", "view"]):
        sub = sub.sort_values("captured_per_codon")
        x, y = np.log10(sub.captured_per_codon.to_numpy()), sub.med_diff.to_numpy()
        cross = np.nan
        for i in range(len(y) - 1):
            if y[i] > 0 >= y[i + 1]:
                cross = float(10 ** (x[i] + (x[i + 1] - x[i]) * y[i] / (y[i] - y[i + 1])))
                break
        state = "crosses" if np.isfinite(cross) else ("never loses" if (y > 0).all() else ("always loses" if (y <= 0).all() else "other"))
        rows.append(dict(model=model, panel=panel, view=view, crossing_captured_per_codon=cross, state=state))
    return pd.DataFrame(rows)


def gene_drivers(cells, genes) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Which gene properties predict losing to pool_equal or gaining over gamma=1 (balanced, fixed-alpha arm)."""
    feats = pd.DataFrame({
        "traffic_distortion": 1 - genes.pcc_K_qbar,           # how far realized occupancy is from K
        "unpredictable_residual": genes.epi_std,             # size of the per-gene epistatic residual
        "sequence_predictability": genes.pcc_K_seq_oracle,   # PCC(K_seq, K)
        "log_length": np.log10(genes.n_codons),
    }, index=genes.index)
    z = (feats - feats.mean()) / feats.std()
    design = np.column_stack([np.ones(N_GENES), z[["traffic_distortion", "unpredictable_residual", "log_length"]].to_numpy()])
    coef_rows, bin_rows = [], []
    for (c, panel, depth), wide in cells.items():
        if c != "nb_fixed":
            continue
        for ref, ref_arm in (("pool_equal", "pool_equal"), ("unity", "predicted_unity")):
            d = (wide[("pcc_L_K", "predicted_gamma_score")] - wide[("pcc_L_K", ref_arm)]).to_numpy()
            beta, *_ = np.linalg.lstsq(design, d, rcond=None)
            fit = design @ beta
            r2 = 1 - np.sum((d - fit) ** 2) / np.sum((d - d.mean()) ** 2)
            coef_rows.append(dict(panel=panel, depth=depth, ref=ref, intercept=beta[0], traffic_distortion=beta[1],
                                  unpredictable_residual=beta[2], log_length=beta[3], r2=r2))
            for feat in feats.columns:
                q = pd.qcut(feats[feat], 5, labels=False, duplicates="drop").to_numpy()
                for b in np.unique(q):
                    m = q == b
                    bin_rows.append(dict(panel=panel, depth=depth, ref=ref, feature=feat, quintile=int(b) + 1,
                                         feature_median=float(np.median(feats[feat].to_numpy()[m])),
                                         med_diff=float(np.median(d[m])), win=float(np.mean(d[m] > 0)),
                                         med_model=float(np.median(wide[("pcc_L_K", "predicted_gamma_score")].to_numpy()[m])),
                                         med_ref=float(np.median(wide[("pcc_L_K", ref_arm)].to_numpy()[m]))))
    return pd.DataFrame(coef_rows), pd.DataFrame(bin_rows)


def matched_unity(cells) -> pd.DataFrame:
    rows = []
    for campaign, arm, uarm in MATCHED:
        for (c, panel, depth), wide in cells.items():
            if c != campaign:
                continue
            for metric in ("pcc_L_K", "local_peak_recall_L_K", "pcc_L_qhat"):
                d = diff(wide[(metric, arm)], wide[(metric, uarm)], metric)
                rows.append(dict(campaign=campaign, arm=arm, unity_arm=uarm, panel=panel, depth=depth, metric=metric, **boot_stats(d, IDX)))
    frame = pd.DataFrame(rows)
    frame["sig"] = np.where(frame.lo > 0, "+", np.where(frame.hi < 0, "-", "0"))
    return frame


def panel_info(cap: pd.DataFrame) -> pd.DataFrame:
    ceiling = pd.read_csv(note(RESULTS / CAMPAIGNS["composite"] / "analysis/identifiability_ceiling_summary.csv"))
    ceiling = ceiling[ceiling.arm == "predicted_gamma_score"][["panel", "depth", "std_log_C_tau", "pcc_H_tau_seq_K", "pcc_H_tau_K"]]
    base = cap[cap.campaign == "nb_fixed"].drop(columns="campaign")
    return base.merge(ceiling, on=["panel", "depth"], how="left")


def main() -> None:
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    cells = load_cells()
    genes = gene_table(next(iter(cells.values())).index)
    print("[verdicts]", flush=True)
    save(cell_verdicts(cells), "cell_verdicts.csv")
    print("[regimes]", flush=True)
    regimes, shares = regime_tables(cells, genes)
    save(regimes, "regime_views.csv")
    save(shares, "queue_share_breakeven.csv")
    cap = captured_depth()
    save(cap, "captured_depth.csv")
    curves = depth_curves(cells, genes, cap)
    save(curves, "depth_curves.csv")
    save(crossings(curves), "depth_crossings.csv")
    print("[drivers]", flush=True)
    coefs, bins = gene_drivers(cells, genes)
    save(coefs, "gene_driver_regression.csv")
    save(bins, "gene_driver_bins.csv")
    save(matched_unity(cells), "matched_gamma_vs_unity.csv")
    save(panel_info(cap), "panel_info.csv")
    save(genes.reset_index()[["transcript_id", "traffic_regime", "n_codons", "epi_std", "pcc_K_seq_oracle", "pcc_K_qbar"]],
         "test_genes.csv")
    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(), command="analyses/analyze_ribounmix_recovery_vs_baselines.py",
                    models=[dict(zip(("key", "campaign", "arm", "unity_campaign", "unity_arm", "unity_matched"), m)) for m in MODELS],
                    bootstrap=dict(resamples=N_BOOT, unit="test gene", seed=42), software=dict(python=platform.python_version(),
                    numpy=np.__version__, pandas=pd.__version__), seconds=round(time.monotonic() - started, 1), inputs=INPUTS,
                    outputs={str(p.relative_to(ROOT)): sha256(p) for p in OUTPUTS})
    (OUT / "computation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(dict(status="completed", seconds=manifest["seconds"], outputs=len(OUTPUTS) + 1), indent=2))


if __name__ == "__main__":
    main()
