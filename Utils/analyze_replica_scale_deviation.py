"""Per-transcript deviation of the replica scale in the HEK replica parquets.

The scale of replica r on transcript t is the v1 per-replica amplitude, the
mean reads per CDS codon S_rt / n_t. Raw scales differ between replicas mostly
by sequencing depth, so each replica is first divided by a depth factor f_r
(median of log ratios over the top quarter of transcripts by pooled reads).
The between-replica variance of the depth-normalised log2 scale has three parts:

* counting noise: Poisson sampling, inflated by PCR duplicates (counting_kappa);
* local differences confined to a few codons, e.g. pile-ups or the initiation
  peak, which do not shrink with coverage (local_log2);
* a transcript-level deviation shared by the whole CDS (tau_log2), which also
  holds regional differences wider than a 10-codon block.

Splitting every CDS into alternating 10-codon blocks isolates the last part
without a noise model: only a shared deviation correlates the two halves, so
the covariance of their between-replica log2 deviations estimates tau^2. The
unshared rest is fitted across expression bins as
counting_kappa * Poisson variance + local_log2^2.

Each transcript is tested against transcripts of similar coverage (its
expression bin b): Var S_rt = kappa_b * mu_rt + phi_b * mu_rt^2, with kappa_b
the bin's unshared variance over Poisson and phi_b from tau_b (chi-square
approximation, coarse below ~5 expected reads). Flagged transcripts inflate
tau and mask each other, so the test runs once more with the bin variances
re-estimated without them.

Outputs in --output-dir:
  replicas.tsv          depth factor per replica, and the total-read factor for comparison
  replica_pairs.tsv     tau of every replica pair, to find the replica that disagrees
  datasets.tsv          tau (95% CI), counting_kappa, local_log2, outlier fraction (well-covered)
  expression_bins.tsv   the decomposition by expected reads in the shallowest replica
  transcripts.parquet   per-transcript reads, scales, deviations, split-half covariance, outlier test
Single-replica datasets are skipped.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = ROOT / "Datasets" / "data" / "weighted_HEK_riboseq_codon_replicas"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "replica_scale_deviation"

PSEUDOCOUNT = 0.5        # reads; E[log(X + 0.5)] = log(mu) + O(mu^-2) for Poisson X
SPLIT_BLOCK = 10         # codons, about one footprint: offset ambiguity rarely crosses halves
WELL_COVERED = 100.0     # expected reads in the shallowest replica for dataset-level tau
MIN_SPLIT_READS = 10.0   # below this, logs of half counts are too noisy for tau
MIN_TRANSCRIPTS = 50
BINS = (0.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, np.inf)
FDR = 0.05
LN2 = np.log(2.0)


def load_replica_counts(path: Path):
    """Return ids [N], CDS codons [N], reads S [N, R], block-half reads [N, R, 2], replica ids.

    Returns None for single-replica datasets. Every transcript must list the
    same replicas, with equal-length profiles of non-negative integer counts.
    """
    names = pq.read_table(path, columns=["replica_ids"]).column("replica_ids").combine_chunks()
    replica_ids = names[0].as_py()
    R = len(replica_ids)
    if (pc.list_value_length(names).to_numpy() != R).any() or (
            names.flatten().to_numpy(zero_copy_only=False).reshape(-1, R) != replica_ids).any():
        raise ValueError(f"{path.stem}: transcripts list different replicas")
    if R < 2:
        return None
    table = pq.read_table(path, columns=["id", "ribo_cds_replicas"])
    profiles = table.column("ribo_cds_replicas").combine_chunks()
    if (pc.list_value_length(profiles).to_numpy() != R).any():
        raise ValueError(f"{path.stem}: replica profiles do not match replica_ids")
    inner = profiles.flatten()                      # one profile per (transcript, replica), row-major
    starts = inner.offsets.to_numpy().astype(np.int64)
    starts -= starts[0]
    length = np.diff(starts)
    lengths = length.reshape(-1, R)
    if (lengths != lengths[:, :1]).any() or (lengths == 0).any():
        raise ValueError(f"{path.stem}: replica profiles of a transcript differ in length or are empty")
    counts = inner.flatten().to_numpy(zero_copy_only=False).astype(np.float64)
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.rint(counts)).any():
        raise ValueError(f"{path.stem}: replica profiles must hold non-negative integer read counts")
    position = np.arange(counts.size) - np.repeat(starts[:-1], length)
    key = 2 * np.repeat(np.arange(length.size), length) + (position // SPLIT_BLOCK) % 2
    halves = np.bincount(key, weights=counts, minlength=2 * length.size).reshape(-1, R, 2)
    ids = np.asarray(table.column("id").to_pylist(), dtype=object)
    return ids, lengths[:, 0], halves.sum(2), halves, replica_ids


def depth_factors(totals: np.ndarray) -> np.ndarray:
    """Median-of-ratios depth factor per replica, geometric mean one.

    Transcripts are selected on pooled reads, not on each replica's reads,
    which would favour upward fluctuations of shallow replicas.
    """
    pooled = totals.sum(1)
    log_s = np.log(totals[pooled >= np.quantile(pooled, 0.75)] + PSEUDOCOUNT)
    log_f = np.median(log_s - log_s.mean(1, keepdims=True), axis=0)
    return np.exp(log_f - log_f.mean())


def split_variance(deviation: np.ndarray, half_deviation: np.ndarray, mu: np.ndarray):
    """Observed, transcript-level (split-half), Poisson-expected log2 variance, and the tau^2 standard error.

    deviation [n, R] and half_deviation [n, R, 2] are row-centred log2 scales,
    mu [n, R] the expected reads. Centring every replica over transcripts too
    removes any depth-factor error, so tau^2 does not depend on normalisation.
    """
    n, R = deviation.shape
    d = deviation - deviation.mean(0)
    h = half_deviation - half_deviation.mean(0)
    dof = (n - 1) * (R - 1)
    shared = (h[..., 0] * h[..., 1]).sum(1)
    return ((d * d).sum() / dof, shared.sum() / dof, (1.0 / mu).mean() / LN2 ** 2,
            shared.std(ddof=1) * np.sqrt(n) / dof)


def tau_summary(tau2: float, se: float) -> dict:
    """tau in log2 units with a normal 95% interval on tau^2, clipped at zero."""
    return {"tau_log2": np.sqrt(max(tau2, 0.0)), "tau_log2_low": np.sqrt(max(tau2 - 1.96 * se, 0.0)),
            "tau_log2_high": np.sqrt(max(tau2 + 1.96 * se, 0.0))}


def bin_variances(deviation, half_deviation, mu, bins, mask) -> np.ndarray:
    """Rows (observed, transcript-level, Poisson variance, n) per expression bin of the masked transcripts.

    NaN rows for bins below MIN_SPLIT_READS or with fewer than MIN_TRANSCRIPTS transcripts.
    """
    parts = np.full((len(BINS) - 1, 4), np.nan)
    for b, lo in enumerate(BINS[:-1]):
        s = mask & (bins == b)
        if lo >= MIN_SPLIT_READS and s.sum() >= MIN_TRANSCRIPTS:
            parts[b] = (*split_variance(deviation[s], half_deviation[s], mu[s])[:3], s.sum())
    return parts


def noise_components(parts: np.ndarray):
    """counting_kappa and local log2 variance from (observed - tau^2)_b = kappa * Poisson_b + local.

    Counting noise shrinks with coverage, local differences do not, so the bins'
    unshared variance against their Poisson variance separates the two.
    """
    observed, tau2, poisson, n = parts[~np.isnan(parts[:, 0])].T
    if len(n) < 2:
        return np.nan, np.nan
    weight = np.sqrt(n) / observed                       # ~1 / standard error of each bin's variance
    design = np.stack([poisson, np.ones_like(poisson)], 1) * weight[:, None]
    (kappa, local), *_ = np.linalg.lstsq(design, (observed - tau2) * weight, rcond=None)
    return kappa, local


def outlier_test(totals: np.ndarray, f: np.ndarray, parts: np.ndarray, bins: np.ndarray):
    """P and BH q values of the Pearson statistic for Var S_rt = kappa_b * mu_rt + phi_b * mu_rt^2.

    kappa_b and phi_b come from the transcript's expression bin, or the nearest
    bin with an estimate. The common scale of each transcript is fitted by
    weighted least squares under that variance: the Poisson estimate (pooled
    reads / sum f) leans on the deepest replica and inflates the statistic when
    depths are unequal.
    """
    valid = np.flatnonzero(~np.isnan(parts[:, 0]))
    nearest = valid[np.abs(np.arange(len(parts))[:, None] - valid).argmin(1)]
    observed, tau2, poisson, _ = parts[nearest[bins]].T
    kappa = np.maximum((observed - tau2) / poisson, 1.0)[:, None]
    phi = np.expm1(np.maximum(tau2, 0.0) * LN2 ** 2)[:, None]         # CV^2 of a lognormal scale
    scale = totals.sum(1, keepdims=True) / f.sum()
    for _ in range(3):
        mu = f * scale
        weight = f ** 2 / (kappa * mu + phi * mu ** 2)                 # 1 / Var(S_rt / f_r)
        scale = (weight * totals / f).sum(1, keepdims=True) / weight.sum(1, keepdims=True)
    mu = f * scale
    p = stats.chi2.sf(((totals - mu) ** 2 / (kappa * mu + phi * mu ** 2)).sum(1), totals.shape[1] - 1)
    return p, stats.false_discovery_control(p)


def analyze_dataset(path: Path):
    loaded = load_replica_counts(path)
    if loaded is None:
        return None
    ids, n_codons, totals, halves, replica_ids = loaded
    name, R = path.stem, len(replica_ids)
    observed = totals.sum(1) > 0
    ids, n_codons, totals, halves = ids[observed], n_codons[observed], totals[observed], halves[observed]

    f = depth_factors(totals)
    mu = totals.sum(1, keepdims=True) * f / f.sum()       # expected reads if the scales agree
    log_scale = np.log2((totals + PSEUDOCOUNT) / (n_codons[:, None] * f))
    deviation = log_scale - log_scale.mean(1, keepdims=True)
    half_log = np.log2((halves + PSEUDOCOUNT) / f[:, None])
    half_deviation = half_log - half_log.mean(1, keepdims=True)
    log2_sd = np.sqrt((deviation ** 2).sum(1) / (R - 1))
    poisson_sd = np.sqrt((1.0 / mu).mean(1)) / LN2
    shallow = mu.min(1)
    bins = np.searchsorted(BINS, shallow, side="right") - 1

    parts = bin_variances(deviation, half_deviation, mu, bins, np.ones(len(ids), bool))
    tested = not np.isnan(parts[:, 0]).all()
    p = q = np.full(len(ids), np.nan)
    if tested:
        p, q = outlier_test(totals, f, parts, bins)
        p, q = outlier_test(totals, f, bin_variances(deviation, half_deviation, mu, bins, q >= FDR), bins)
    flagged = q < FDR
    counting_kappa, local = noise_components(parts)

    well = shallow >= WELL_COVERED
    tau2 = tau2_se = share = tau2_inliers = outlier_fraction = np.nan
    if well.sum() >= MIN_TRANSCRIPTS:
        total_var, tau2, _, tau2_se = split_variance(deviation[well], half_deviation[well], mu[well])
        share = tau2 / total_var
        inlier = well & ~flagged
        tau2_inliers = split_variance(deviation[inlier], half_deviation[inlier], mu[inlier])[1]
        outlier_fraction = np.mean(flagged[well]) if tested else np.nan

    reads = totals.sum(0)
    total_factor = reads / np.exp(np.log(reads).mean())
    replica_rows = [{"dataset": name, "replica_id": rid, "reads": reads[i], "depth_factor": f[i],
                     "total_read_factor": total_factor[i],
                     "composition_log2": np.log2(total_factor[i] / f[i])}
                    for i, rid in enumerate(replica_ids)]

    pair_rows = []
    for a, b in itertools.combinations(range(R), 2):
        s = mu[:, [a, b]].min(1) >= WELL_COVERED
        if s.sum() >= MIN_TRANSCRIPTS:
            x, h = log_scale[s][:, [a, b]], half_log[s][:, [a, b]]
            total_var, tau2_ab, _, se = split_variance(x - x.mean(1, keepdims=True), h - h.mean(1, keepdims=True),
                                                       mu[s][:, [a, b]])
            pair_rows.append({"dataset": name, "replica_a": replica_ids[a], "replica_b": replica_ids[b],
                              "n_well_covered": int(s.sum()), **tau_summary(tau2_ab, se),
                              "observed_log2_sd": np.sqrt(total_var)})

    bin_rows = []
    for b, (lo, hi) in enumerate(zip(BINS[:-1], BINS[1:])):
        s = bins == b
        total_var, tau2_b, poisson_var, _ = parts[b]
        bin_rows.append({
            "dataset": name, "expected_reads_shallowest": f"[{lo:g}, {hi:g})", "n_transcripts": int(s.sum()),
            # RMS, not median: a median SD over R - 1 dof sits well below the true SD.
            # The Poisson (delta-method) value overstates the noise below ~10 reads.
            "rms_log2_sd": np.sqrt(np.mean(log2_sd[s] ** 2)) if s.any() else np.nan,
            "rms_poisson_log2_sd": np.sqrt(np.mean(poisson_sd[s] ** 2)) if s.any() else np.nan,
            "tau_log2": np.sqrt(max(tau2_b, 0.0)), "transcript_level_share": tau2_b / total_var,
            "unshared_over_poisson": (total_var - tau2_b) / poisson_var,
            "outlier_fraction": np.mean(flagged[s]) if s.any() and tested else np.nan})

    dataset_row = {"dataset": name, "n_replicas": R, "n_transcripts": len(ids),
                   "n_without_reads": int((~observed).sum()), "depth_fold": f.max() / f.min(),
                   "max_abs_composition_log2": np.abs(np.log2(total_factor / f)).max(),
                   "median_log2_sd": np.median(log2_sd), "n_well_covered": int(well.sum()),
                   **tau_summary(tau2, tau2_se), "tau_log2_inliers": np.sqrt(max(tau2_inliers, 0.0)),
                   "tau_cv": np.sqrt(np.expm1(max(tau2, 0.0) * LN2 ** 2)),
                   "transcript_level_share": share, "counting_kappa": counting_kappa,
                   "local_log2": np.sqrt(max(local, 0.0)), "outlier_fraction": outlier_fraction}

    transcripts = pd.DataFrame({
        "dataset": name, "transcript_id": ids, "n_codons": n_codons,
        "reads": list(totals.astype(np.int64)),          # per replica, in replicas.tsv order
        "log2_scale": list(log_scale),                    # depth-normalised log2 reads per codon
        "expected_reads_shallowest": shallow, "log2_sd": log2_sd,
        "log2_max_min_ratio": log_scale.max(1) - log_scale.min(1),
        "poisson_log2_sd": poisson_sd,
        "poisson_dispersion": ((totals - mu) ** 2 / mu).sum(1) / (R - 1),
        # transcript-level log2 variance without counting noise: unbiased from ~10 expected
        # reads in the shallowest replica, noisy per transcript, so average it over groups
        "split_half_cov": (half_deviation[..., 0] * half_deviation[..., 1]).sum(1) / (R - 1),
        "p_value": p, "q_value": q})
    return replica_rows, pair_rows, dataset_row, bin_rows, transcripts


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--datasets", nargs="+", metavar="NAME", help="default: every parquet in --input-dir")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    paths = ([args.input_dir / f"{name}.parquet" for name in args.datasets] if args.datasets
             else sorted(args.input_dir.glob("*.parquet")))
    if not paths:
        raise FileNotFoundError(f"No parquet files in {args.input_dir}")
    replicas, pairs, datasets, bins, transcripts = [], [], [], [], []
    for path in paths:
        result = analyze_dataset(path)
        if result is None:
            print(f"{path.stem}: single replica, skipped")
            continue
        replicas += result[0]
        pairs += result[1]
        datasets.append(d := result[2])
        bins += result[3]
        transcripts.append(result[4])
        print(f"{d['dataset']}: R={d['n_replicas']} transcripts={d['n_transcripts']} "
              f"depth_fold={d['depth_fold']:.2f} tau_log2={d['tau_log2']:.3f} "
              f"[{d['tau_log2_low']:.3f}, {d['tau_log2_high']:.3f}] local_log2={d['local_log2']:.3f} "
              f"counting_kappa={d['counting_kappa']:.2f} outliers={d['outlier_fraction']:.1%}", flush=True)
    if not datasets:
        raise ValueError("No dataset with at least two replicas")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(replicas).to_csv(args.output_dir / "replicas.tsv", sep="\t", index=False)
    pd.DataFrame(pairs).to_csv(args.output_dir / "replica_pairs.tsv", sep="\t", index=False)
    pd.DataFrame(datasets).to_csv(args.output_dir / "datasets.tsv", sep="\t", index=False)
    pd.DataFrame(bins).to_csv(args.output_dir / "expression_bins.tsv", sep="\t", index=False)
    pd.concat(transcripts, ignore_index=True).to_parquet(args.output_dir / "transcripts.parquet", index=False)
    print(f"Replica scale deviation: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
