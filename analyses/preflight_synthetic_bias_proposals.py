#!/usr/bin/env python3
"""Training-only oracle pilot: diagnose pooling before creating count libraries.

Artificial coefficients are fixed before results and are not empirical bias
estimates. No count files, fitted sequence predictors, or test data are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import nbinom

from analyze_synthetic_pooling_diagnostic import metrics, normalize, test_rows
from analyze_synthetic_rank_metrics import write_csv


def motif_id(word):
    code = 0
    for base in word:
        code = 4 * code + "ACGT".index(base)
    return code


def oracle_h(q, a):
    raw = q[None, :] * np.exp(a)
    return raw / raw.mean(axis=1, keepdims=True)


def nb2_kl(true_mu, predicted_mu, alpha):
    r = 1 / alpha
    return r * np.log((r + predicted_mu) / (r + true_mu)) + true_mu * np.log(
        true_mu * (r + predicted_mu) / (predicted_mu * (r + true_mu)))


def checks():
    q = np.array([.5, 1.5, 1.5, .5])
    a = np.array([-1., -1., 2., 2.])
    h = oracle_h(q, np.stack([a, -a]))
    assert np.allclose(h.mean(axis=0), q, atol=1e-14)
    true_mu, predicted_mu, alpha = 3.7, 1.9, .1
    r = 1 / alpha
    y = np.arange(int(nbinom.ppf(1 - 1e-13, r, r / (r + true_mu))) + 1)
    actual = np.sum(nbinom.pmf(y, r, r / (r + true_mu)) * (
        nbinom.logpmf(y, r, r / (r + true_mu)) - nbinom.logpmf(y, r, r / (r + predicted_mu))))
    assert np.isclose(actual, nb2_kl(true_mu, predicted_mu, alpha), atol=2e-11, rtol=0)
    return {"binary_balanced_mass_pool_identity": True, "nb2_KL_checked_by_scipy_probability_sum": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cohort-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260930)
    args = parser.parse_args()
    if args.cohort_size < 64 or args.cohort_size % 2:
        raise ValueError("Use an even cohort size >=64")
    root = Path(__file__).resolve().parents[1]
    source = args.source_root
    split = json.loads((source / "transcript_split_manifest.json").read_text())
    train_sets = [set(ids) for ids in split["panel_train_eligible_ids"].values()]
    if any(s != train_sets[0] for s in train_sets):
        raise ValueError("Pilot requires the same training split across the frozen arms")
    train_ids = train_sets[0]
    heldout = set(split["common_test_ids"]) | set(split["common_validation_ids"])
    if train_ids & heldout:
        raise ValueError("Training/held-out overlap")
    ranked = sorted(train_ids, key=lambda t: hashlib.sha256(f"{args.seed}|{t}".encode()).hexdigest())
    selected = set(ranked[:args.cohort_size])
    q_profiles = {r["transcript_id"]: np.asarray(r["q_bar"], dtype=float)
                  for r in test_rows(source / "data/no_bias/oracle.parquet", ["transcript_id", "q_bar"],
                                     selected, id_column="transcript_id")}
    sequences = {r["transcript_id"]: r["codons"] for r in test_rows(
        root / "Datasets/data/sequence/MANE.selection.sequence_embeddings_with_css.parquet",
        ["transcript_id", "codons"], selected, id_column="transcript_id")}
    if set(sequences) != selected or set(q_profiles) != selected:
        raise ValueError("Incomplete pilot cohort")
    # All prototypes score the identical full-fragment CDS interior. Maximum
    # left distance is 13 nt; maximum right distance incl. P codon is 19 nt.
    ids = [t for t in ranked[:args.cohort_size] if len(q_profiles[t]) >= 20]
    if len(ids) != args.cohort_size:
        raise ValueError("Pilot has too-short sequences; no silent cohort substitution")
    train_frequency = json.loads((source / "feature_definition.json").read_text())["training_frequencies"]["gc_third"]
    rng = np.random.default_rng(args.seed)
    theta5 = rng.normal(size=(4, 64))
    theta3 = rng.normal(size=(4, 64))
    theta_gc = np.array([-1.2, -.4, .4, 1.2])
    candidates = [(u, v) for u in (11, 12, 13) for v in (13, 14, 15, 16) if 28 <= u + 3 + v <= 31]
    # Candidate weights and coefficients are constructed stress settings,
    # not measurements. They are independent of q and evaluation outcomes.
    mixtures = rng.dirichlet(np.ones(len(candidates)), size=4)
    strengths = (.5, 1., 1.5)
    specs = [("no_bias", 0., 2), ("current_binary_complementary", .5, 2)] + [
        (kind, strength, 4) for kind in ("fixed_boundary_multimotif", "variable_boundary_capture")
        for strength in strengths]
    panels = {(kind, strength): [] for kind, strength, _ in specs}
    records = []
    convention_checks = checks()
    max_h_error = max_mass_error = max_score_error = 0.
    for tid in ids:
        codons = sequences[tid]
        full_q = q_profiles[tid]
        n = len(full_q)
        if len(codons) != n + 1 or codons[-1] not in ("TAA", "TAG", "TGA"):
            raise ValueError("P-site/sequence terminal support mismatch")
        take = np.arange(5, n - 6)
        q = normalize(full_q[take])
        sequence = "".join(codons[:-1])
        boundary_fields = {}
        for u, v in set(candidates + [(12, 15)]):
            fragments = [sequence[3 * i - u:3 * i + 3 + v] for i in take]
            if any(len(x) != u + 3 + v for x in fragments):
                raise ValueError("Incomplete fragment silently truncated")
            m5 = np.array([motif_id(x[:3]) for x in fragments])
            m3 = np.array([motif_id(x[-3:]) for x in fragments])
            gc = np.array([(x.count("G") + x.count("C")) / len(x) for x in fragments])
            boundary_fields[(u, v)] = (m5, m3, gc)
        f = (np.array([codons[i][2] in "GC" for i in take], dtype=float) - train_frequency) / np.sqrt(
            train_frequency * (1 - train_frequency))
        for kind, strength, D in specs:
            if kind == "no_bias":
                a = np.zeros((2, len(q)))
            elif kind == "current_binary_complementary":
                a = np.stack([strength * f, -strength * f])
            else:
                capture = np.zeros((D, len(q)))
                used = [(12, 15)] if kind == "fixed_boundary_multimotif" else candidates
                for index, boundary in enumerate(used):
                    m5, m3, gc = boundary_fields[boundary]
                    retention = expit(strength * theta5[:, m5]) * expit(strength * theta3[:, m3]) * expit(
                        strength * theta_gc[:, None] * 6 * (gc[None, :] - .5))
                    weights = np.ones(D) if len(used) == 1 else mixtures[:, index]
                    capture += weights[:, None] * retention
                if np.any(capture <= 0) or np.any(capture > 1):
                    raise ValueError("Capture probability out of range")
                raw_a = np.log(capture)
                a = raw_a - raw_a.mean(axis=0, keepdims=True)
            h = oracle_h(q, a)
            H = normalize(np.exp(np.log(h).mean(axis=0)))
            max_h_error = max(max_h_error, float(np.max(np.abs(H - q))))
            max_mass_error = max(max_mass_error, float(np.max(np.abs(h.mean(axis=1) - 1))))
            P = h.mean(axis=0)
            C = 8 / (2 * D)
            # Equal C, R, alpha and observation weights, known fixed C: the
            # population NB2-only positional optimum is the arithmetic pool.
            score = np.sum((P[None, :] - h) / (P[None, :] * (1 + .1 * C * P[None, :])), axis=0)
            max_score_error = max(max_score_error, float(np.max(np.abs(score))))
            key = (kind, strength)
            panels[key].append((q, h))
            m = metrics(P, q)
            record = {"family": kind, "strength": strength, "transcript_id": tid, "n_positions": len(q),
                      "n_datasets": D, "depth_per_dataset_replica": C, "cohort_part": "weight_fit" if len(panels[key]) <= len(ids) // 2 else "weight_check"}
            record.update({"equal_pool_" + k: v for k, v in m.items()})
            record["shared_log_bias_max_abs"] = float(np.max(np.abs(a.mean(axis=0))))
            record["log_bias_variance_position_sd"] = float(np.std(np.var(a, axis=0)))
            record["global_pool_" + "rmse"] = float("nan")
            record["known_scale_nb2_unity_excess_nll_per_codon"] = float(2 * np.sum(nb2_kl(C * h, C * P[None, :], .1)) / len(q))
            record["artifact_top_decile_fdp"] = float(np.sum((P > np.quantile(P, .9)) & (q <= np.quantile(q, .9))) / np.sum(P > np.quantile(P, .9)))
            records.append(record)
    if max_h_error > 1e-12 or max_mass_error > 1e-12 or max_score_error > 1e-11:
        raise ValueError("Reference/mass/NB2 optimum invariant failed")
    summaries = []
    fitted_weights = []
    for kind, strength, D in specs:
        panel = panels[(kind, strength)]
        half = len(panel) // 2
        def mse(weights, subset):
            return np.mean([np.mean((weights @ h - q) ** 2) for q, h in subset])
        def gradient(weights):
            return np.mean([2 * np.mean(h * (weights @ h - q)[None, :], axis=1) for q, h in panel[:half]], axis=0)
        opt = minimize(lambda w: mse(w, panel[:half]), np.ones(D) / D, jac=gradient, method="SLSQP",
                       bounds=[(0, 1)] * D, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1,
                                                        "jac": lambda w: np.ones(D)}],
                       options={"ftol": 1e-12, "maxiter": 500})
        if not opt.success or np.min(opt.x) < -1e-10 or abs(opt.x.sum() - 1) > 1e-10:
            raise ValueError("Global pooling weight diagnostic did not converge")
        if mse(opt.x, panel[:half]) > mse(np.ones(D) / D, panel[:half]) + 1e-10:
            raise ValueError("Optimized training weights worse than uniform")
        selected_records = [r for r in records if r["family"] == kind and r["strength"] == strength]
        for rec, (q, h) in zip(selected_records, panel, strict=True):
            rec["global_pool_rmse"] = float(np.sqrt(np.mean((opt.x @ h - q) ** 2)))
        fitted_weights.append({"family": kind, "strength": strength, "weights": opt.x.tolist(),
                               "n_weight_fit": half, "n_weight_check": half, "oracle_assisted": True,
                               "objective": "Mean per-transcript MSE, fixed nonnegative global weights"})
        for part in ("weight_fit", "weight_check"):
            group = [r for r in selected_records if r["cohort_part"] == part]
            for metric in [k for k in records[0] if k.startswith(("equal_pool_", "global_pool_", "known_scale_", "artifact_", "log_bias_variance_"))]:
                values = np.asarray([r[metric] for r in group])
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite pilot metric")
                summaries.append({"family": kind, "strength": strength, "cohort_part": part, "metric": metric,
                                  "n_valid": len(group), "median": float(np.median(values)),
                                  "q10": float(np.quantile(values, .1)), "q90": float(np.quantile(values, .9))})
        print(f"Preflight: {kind}, strength={strength}, optimized weights={np.round(opt.x, 4).tolist()}", flush=True)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    for name, data in [("per_transcript.csv", records), ("summary.csv", summaries)]:
        if (out / name).exists():
            raise FileExistsError(out / name)
        write_csv(out / name, data)
    (out / "pilot_design.json").write_text(json.dumps({
        "seed": args.seed, "selected_training_ids_in_order": ids, "n_positions_trimmed_left": 5,
        "n_positions_trimmed_right": 6, "coordinate_convention": "0-based P-site codon i; footprint [3i-u,3i+3+v)",
        "theta5": theta5.tolist(), "theta3": theta3.tolist(), "theta_gc": theta_gc.tolist(),
        "candidate_boundaries_u_v": candidates, "mixtures": mixtures.tolist(),
        "strengths": strengths, "coefficient_status": "Constructed illustrative stress values; not empirically fitted",
        "panel_rule": "Subtract per-position mean log capture over four datasets; exact H=q control",
        "known_scale_nb2_case": "Equal known per-dataset depth, two replicas, alpha=.1, uniform observation weights; NB2-only population optimum L=P. Composite objective and neural model not evaluated."
    }, indent=2) + "\n")
    (out / "optimized_pool_weights.json").write_text(json.dumps(fitted_weights, indent=2) + "\n")
    (out / "checks.json").write_text(json.dumps({**convention_checks,
        "cohort_count": len(ids), "no_validation_or_test_ids": not bool(selected & heldout),
        "max_H_q_abs_error": max_h_error, "max_expected_shape_mean_one_error": max_mass_error,
        "max_nb2_population_score_at_pool_abs_error": max_score_error,
        "all_weight_optimizations_converged": True,
        "limitations": ["Constructed pilot coefficients, not calibration or a model benchmark.",
                        "256 training transcripts with half used for oracle-assisted global pool weights; other half only checks transfer.",
                        "H=q follows deliberate log balancing; an empirical panel need not satisfy it.",
                        "Pilot compares interior-normalized shapes, unlike earlier all-sense-codon diagnostics.",
                        "No counts generated, no sequence model or gamma=1 training, no full-objective optimum computed.",
                        "One fixed coefficient seed and one training cohort; no candidate picked using test outcomes."]}, indent=2) + "\n")


if __name__ == "__main__":
    main()
