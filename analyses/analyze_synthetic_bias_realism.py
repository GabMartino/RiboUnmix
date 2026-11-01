#!/usr/bin/env python3
"""Read-only diagnostics of target stochasticity and the original ten bias fields.

Uses the frozen controlled test cohort. Applying historical bias annotations to
the controlled q is an oracle diagnostic, not a replay of historical counts or
a trained gamma=1 baseline. No models or observations are generated here.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import spearmanr

from analyze_synthetic_pooling_diagnostic import metrics, normalize, test_rows
from analyze_synthetic_rank_metrics import correlation, vector, write_csv


CASES = [f"{end}prime_{word}" for end in (3, 5) for word in ("aa", "cc", "gg", "uu")] + [
    "au_fraction_gt_0p7", "gc_fraction_gt_0p7"]


def summarize(rows, groups, excluded=()):
    result = []
    keys = sorted({tuple(row[k] for k in groups) for row in rows})
    names = [k for k in rows[0] if k not in (*groups, *excluded)]
    for key in keys:
        selected = [r for r in rows if tuple(r[k] for k in groups) == key]
        for name in names:
            values = np.asarray([r[name] for r in selected], dtype=float)
            finite = values[np.isfinite(values)]
            result.append(dict(zip(groups, key)) | {
                "metric": name, "n_total": len(values), "n_valid": len(finite),
                "median": float(np.median(finite)) if finite.size else float("nan"),
                "q10": float(np.quantile(finite, .1)) if finite.size else float("nan"),
                "q90": float(np.quantile(finite, .9)) if finite.size else float("nan")})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source = args.source_root
    test_ids = set(json.loads((source / "transcript_split_manifest.json").read_text())["common_test_ids"])
    if len(test_ids) != 1920:
        raise ValueError("Unexpected frozen cohort")
    q = {r["transcript_id"]: normalize(vector(r["q_bar"], len(r["q_bar"])))
         for r in test_rows(source / "data/no_bias/oracle.parquet", ["transcript_id", "q_bar"],
                            test_ids, id_column="transcript_id")}
    K = {}
    for row in test_rows(root / "Datasets/Synthetic_data/artificial_ground_truth_kinetics_target_mean_one.parquet",
                         ["transcript_id", "sample", "rib_profile"], test_ids, id_column="transcript_id"):
        tid = row["transcript_id"]
        if row["sample"] != "kinetics_target" or tid in K:
            raise ValueError("Malformed kinetic target")
        K[tid] = vector(row["rib_profile"], len(q[tid]))
        if not np.isclose(K[tid].mean(), 1, atol=2e-12, rtol=0):
            raise ValueError("K is not mean one")
    if set(K) != test_ids or set(q) != test_ids:
        raise ValueError("Incomplete oracle cohort")
    oracle_rows = [{"transcript_id": tid, "n_codons": len(q[tid]), **metrics(K[tid], q[tid])}
                   for tid in sorted(test_ids)]
    print("Loaded aligned K and controlled q: 1920 transcripts", flush=True)

    snapshot = json.loads((args.snapshot / "analysis_manifest.json").read_text())
    saved = {}
    with (args.snapshot / "per_transcript.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            saved[(row["task_id"], row["transcript_id"])] = row
    encoding = yaml.safe_load((root / "Datasets/encodings/codon_encoding.yaml").read_text())
    stop_ids = {int(encoding[c]) for c in ("TAA", "TAG", "TGA")}
    fitted_rows = []
    for task, outputs in snapshot["task_outputs"].items():
        seen = set()
        for row in test_rows(Path(outputs["shared_profiles"]),
                             ["transcript_id", "transcript_length", "L_t", "valid_position_mask", "codon_ids", "run_id"],
                             test_ids, id_column="transcript_id"):
            tid = row["transcript_id"]
            n = len(q[tid])
            if (tid in seen or row["run_id"] != task or row["transcript_length"] != n + 1
                    or row["valid_position_mask"] != [True] * (n + 1)
                    or len(row["codon_ids"]) != n + 1 or row["codon_ids"][-1] not in stop_ids):
                raise ValueError("Unexpected fitted profile support")
            seen.add(tid)
            L = normalize(vector(row["L_t"], n + 1)[:-1])
            prior = saved[(task, tid)]
            mq, mk = metrics(L, q[tid]), metrics(L, K[tid])
            if not np.isclose(mq["pcc"], float(prior["L_q_pcc"]), atol=2e-7, rtol=2e-6):
                raise ValueError("New L-q comparison does not match frozen audit")
            rec = {"task_id": task, "regime": prior["regime"], "arm": prior["arm"],
                   "transcript_id": tid, "n_codons": n}
            rec.update({"L_q_" + k: v for k, v in mq.items()})
            rec.update({"L_K_" + k: v for k, v in mk.items()})
            rec["error_alignment_pcc"] = correlation(L - q[tid], K[tid] - q[tid])
            fitted_rows.append(rec)
        if seen != test_ids:
            raise ValueError("Incomplete fitted cohort")
        print(f"Scored K and q alignment: {task}", flush=True)

    biases = {}
    for case in CASES:
        path = root / "Datasets/Synthetic_data/bias_profile" / f"artificial_bias_{case}_compendium_added_bias_only.parquet"
        selected = {}
        counts = {}
        roles = {}
        for row in test_rows(path, ["transcript_id", "sample", "added_bias"], test_ids, id_column="transcript_id"):
            tid = row["transcript_id"]
            b = 1 + np.asarray(row["added_bias"], dtype=float)
            if b.shape != q[tid].shape or not np.isfinite(b).all() or np.any(b < 1):
                raise ValueError("Invalid historical amplification bias")
            if tid in selected and not np.array_equal(selected[tid], b):
                raise ValueError("Bias differs between replicate annotation and mean")
            selected[tid] = b
            counts[tid] = counts.get(tid, 0) + 1
            roles.setdefault(tid, set()).add(row["sample"])
        if set(selected) != test_ids or any(n != 3 for n in counts.values()) or any(len(r) != 3 for r in roles.values()):
            raise ValueError("Incomplete historical bias annotation cohort")
        biases[case] = selected
        print(f"Checked all three annotations: {case}", flush=True)

    panels = {"all_ten": CASES, "end_eight": CASES[:8], "three_prime_four": CASES[:4],
              "five_prime_four": CASES[4:8], "composition_two": CASES[8:]}
    old_rows = []
    for tid in sorted(test_ids):
        target = q[tid]
        for case in CASES:
            biased = target * biases[case][tid]
            old_rows.append({"panel": case, "transcript_id": tid, "n_datasets": 1,
                             "raw_expected_mass_ratio": float(biased.mean()),
                             **metrics(normalize(biased), target)})
        for name, cases in panels.items():
            B = np.stack([biases[c][tid] for c in cases])
            h = B * target
            equal_budget_pool = np.mean(h / h.mean(axis=1, keepdims=True), axis=0)
            original_mass_pool = normalize(h.mean(axis=0))
            H = normalize(target * np.exp(np.log(B).mean(axis=0)))
            for label, profile in [("equal_budget_pool", equal_budget_pool),
                                   ("original_mass_pool", original_mass_pool), ("geometric_reference", H)]:
                old_rows.append({"panel": name + "_" + label, "transcript_id": tid,
                                 "n_datasets": len(cases), "raw_expected_mass_ratio": float(h.mean()),
                                 **metrics(profile, target)})
    for row in oracle_rows[:8]:
        tid = row["transcript_id"]
        if not np.isclose(row["spearman"], spearmanr(K[tid], q[tid]).statistic, atol=1e-12):
            raise ValueError("Independent scipy rank check failed")
    oracle_summary = summarize([{"comparison": "K_q", **r} for r in oracle_rows], ["comparison"],
                               excluded=("transcript_id", "n_codons"))
    fitted_summary = summarize(fitted_rows, ["task_id", "regime", "arm"], excluded=("transcript_id", "n_codons"))
    bias_summary = summarize(old_rows, ["panel"], excluded=("transcript_id", "n_datasets"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in [("kinetic_oracle_per_transcript.csv", oracle_rows), ("kinetic_oracle_summary.csv", oracle_summary),
                       ("fitted_kinetic_alignment_per_transcript.csv", fitted_rows), ("fitted_kinetic_alignment_summary.csv", fitted_summary),
                       ("original_bias_per_transcript.csv", old_rows), ("original_bias_summary.csv", bias_summary)]:
        path = args.output_dir / name
        if path.exists():
            raise FileExistsError(path)
        write_csv(path, rows)
    checks = {
        "test_transcripts": len(test_ids), "frozen_fits": len(snapshot["task_outputs"]),
        "historical_bias_fields": len(CASES), "replicate_annotations_checked_per_field": 3,
        "independent_scipy_rank_checks": 8,
        "checks": ["K, controlled q, fitted L, and old bias annotations aligned on identical sense-codon support.",
                   "Frozen fitted L-q PCC independently reproduced on every task/transcript.",
                   "Every historical bias annotation identical across rep1, rep2, and mean."],
        "limitations": ["K-q disagreement is not a mathematically established prediction ceiling: K excludes traffic and finite trajectory variation.",
                        "Bias pooling uses historical annotations with controlled q; not historical count replay or evaluation of a historical model.",
                        "No empirical bias calibration, simulator modification, training, or checkpoint selection performed.",
                        "Descriptive medians conditional on one previously opened test cohort; no training-seed uncertainty interval."]}
    (args.output_dir / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2), flush=True)


if __name__ == "__main__":
    main()
