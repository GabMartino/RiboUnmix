#!/usr/bin/env python3
"""Apply the saved four capture mechanisms to two saved TASEP replicas.

K remains a reference, never the count-generating signal. Conditional means
are E * replica_exposure[r] * q[r] * capture[d], with NO normalization after
capture. A separate output root and dataset names protect historical results.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Iterator
import uuid

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
import yaml

from run_synthetic_capture_bias import CountWriter, file_hash, load_design as load_capture_design, load_K, write_json
from Utils.synthetic_capture_features import capture_effects, fragment_features, make_coefficients, stable_seed

ROOT = Path(__file__).resolve().parent
DEFAULT_DESIGN = ROOT / "config/experiment_designs/synthetic_tasep_capture_bias.yaml"
DEFAULT_OUTPUT = ROOT / "Datasets/Synthetic_tasep_capture_data"
STUDY_ID = "synthetic_tasep_capture_no_product_normalization_v1"
ROLES = {"replicate_1_mean_psite_occupancy": 0, "replicate_2_mean_psite_occupancy": 1}
BIO_SCHEMA = pa.schema([
    ("transcript_id", pa.string()), ("q_rep1", pa.list_(pa.float64())),
    ("q_rep2", pa.list_(pa.float64())), ("q_bar", pa.list_(pa.float64())),
    ("raw_occupancy_means", pa.list_(pa.float64())),
    ("complete_fragment_mask", pa.list_(pa.bool_())),
])


def resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def exposure_name(value: float) -> str:
    return "exposure_" + format(value, ".12g").replace(".", "p")


def load_design(path: Path) -> tuple[dict, dict, dict[str, Path], dict]:
    """Resolve new settings and authenticate the unchanged capture coefficients."""
    design = yaml.safe_load(path.read_text())
    if design.get("study_id") != STUDY_ID:
        raise ValueError("Unexpected TASEP capture study_id")
    if design["occupancy_scale"] not in {"mean_one_before_capture", "raw_occupancy"}:
        raise ValueError("Unknown occupancy_scale")
    for name in ("exposures", "replica_exposures"):
        values = np.asarray(design[name], dtype=np.float64)
        if values.ndim != 1 or not values.size or np.any(values <= 0) or not np.isfinite(values).all():
            raise ValueError(f"{name} must contain positive finite exposures")
        design[name] = values.tolist()
    if len(design["replica_exposures"]) != 2:
        raise ValueError("The saved TASEP collection supplies exactly two replicas")
    if len({exposure_name(x) for x in design["exposures"]}) != len(design["exposures"]):
        raise ValueError("Repeated or ambiguously named exposures")
    if not np.isfinite(design["nb2_alpha"]) or design["nb2_alpha"] <= 0:
        raise ValueError("nb2_alpha must be positive and finite")
    if not isinstance(design["count_seed"], int) or design["count_seed"] < 0:
        raise ValueError("count_seed must be a nonnegative integer")
    capture_path = resolve(design["capture_design"])
    capture, paths = load_capture_design(capture_path)
    paths.update(capture_design=capture_path,
                 capture_coefficients=resolve(design["capture_coefficients"]),
                 occupancy=resolve(design["occupancy_replicates"]))
    for source in paths.values():
        if not source.is_file():
            raise FileNotFoundError(source)
    coefficients = json.loads(paths["capture_coefficients"].read_text())
    if coefficients != make_coefficients(capture, capture["feature_frequencies"]):
        raise ValueError("Saved capture coefficients do not match their design")
    return design, capture, paths, coefficients


def iter_occupancy_pairs(path: Path) -> Iterator[tuple[str, np.ndarray]]:
    """Stream adjacent replica rows as [2, codons]; reject missing/duplicate roles."""
    current_id, current = None, {}
    with pq.ParquetFile(path) as source:
        for batch in source.iter_batches(batch_size=64, columns=["sample", "transcript_id", "rib_profile"], use_threads=False):
            for sample, tid, profile in zip(*batch.columns):
                tid, sample = tid.as_py(), sample.as_py()
                if tid != current_id and current_id is not None:
                    if set(current) != {0, 1}:
                        raise ValueError(f"Missing occupancy replica: {current_id}")
                    yield current_id, np.stack([current[0], current[1]])
                    current = {}
                current_id = tid
                if sample not in ROLES or ROLES[sample] in current:
                    raise ValueError(f"Unknown or duplicate occupancy role: {tid}/{sample}")
                current[ROLES[sample]] = profile.values.to_numpy(zero_copy_only=False)
    if current_id is not None:
        if set(current) != {0, 1}:
            raise ValueError(f"Missing occupancy replica: {current_id}")
        yield current_id, np.stack([current[0], current[1]])


def biological_profiles(raw: np.ndarray, scale: str) -> np.ndarray:
    """Convert [2,n] occupancies into pre-capture signals; never use capture here."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[0] != 2 or raw.shape[1] == 0:
        raise ValueError("Occupancy must have shape [2, nonempty codons]")
    if not np.isfinite(raw).all() or np.any(raw < 0):
        raise ValueError("Occupancy must be finite and nonnegative")
    if scale == "raw_occupancy":
        return raw.copy()
    if scale != "mean_one_before_capture":
        raise ValueError("Unknown occupancy scale")
    means = raw.mean(axis=1, keepdims=True)
    if np.any(means <= 0):
        raise ValueError("Cannot give a zero-occupancy replica mean-one units")
    return raw / means


def generating_means(q: np.ndarray, capture: np.ndarray, exposure: float,
                     replica_exposures: list[float]) -> np.ndarray:
    """Return [2,n] NB2 means. In particular, do NOT divide by mean(q*capture)."""
    return exposure * np.asarray(replica_exposures)[:, None] * q * capture[None, :]


def sample_counts(mu: np.ndarray, alpha: float, seed: int) -> np.ndarray:
    """Sample NB2 conditional on a TASEP replica, retaining genuine zero means."""
    if not np.isfinite(mu).all() or np.any(mu < 0) or not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("NB2 means must be nonnegative; dispersion must be positive")
    size = 1 / alpha
    rng = np.random.Generator(np.random.PCG64(seed))
    counts = rng.negative_binomial(size, size / (size + mu))
    if counts.max(initial=0) > np.iinfo(np.int32).max:
        raise OverflowError("Count does not fit int32")
    return counts.astype(np.int32)


def count_seed(design: dict, dataset: str, strength: float, exposure: float,
               tid: str, replica: int) -> int:
    """Path- and iteration-independent address for each count replica."""
    return stable_seed(design["count_seed"], STUDY_ID, dataset, strength,
                       design["occupancy_scale"], exposure,
                       design["replica_exposures"][replica], tid, replica)


def load_sequences(path: Path, selected: set[str], kinetics: dict) -> tuple[dict[str, str], list[dict]]:
    """Keep compact DNA strings; preserve the legacy K/P-site coordinate support."""
    sequences, partials = {}, []
    with pq.ParquetFile(path) as source:
        for batch in source.iter_batches(batch_size=64, columns=["transcript_id", "codons"], use_threads=False):
            for tid, values in zip(*batch.columns):
                tid = tid.as_py()
                if tid not in selected:
                    continue
                codons = values.as_py()
                if tid in sequences or len(codons) != len(kinetics[tid]) + 1:
                    raise ValueError(f"Duplicate or misaligned K/CDS: {tid}")
                if codons[-1] not in {"TAA", "TAG", "TGA"}:
                    if len(codons[-1]) not in (1, 2) or set(codons[-1]) - set("ACGT"):
                        raise ValueError(f"Invalid omitted terminal record: {tid}")
                    partials.append({"transcript_id": tid, "omitted_terminal_fragment": codons[-1]})
                sequences[tid] = "".join(codons[:-1])
    if set(sequences) != selected:
        raise ValueError(f"Missing sequences: {sorted(selected-set(sequences))[:5]}")
    return sequences, partials


def prepare(design_path: Path = DEFAULT_DESIGN, output: Path = DEFAULT_OUTPUT,
            limit: int | None = None, flush_transcripts: int = 128) -> dict:
    """Write a complete new collection atomically, with replayable biological truth."""
    if flush_transcripts < 1 or limit is not None and limit < 1:
        raise ValueError("Invalid subset limit or flush size")
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with (output.parent / f".{output.name}.prepare.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite {output}")
        design, capture, paths, coefficients = load_design(design_path)
        sources = {**paths, "design": design_path.resolve(), "generator": Path(__file__).resolve(),
                   "count_writer": ROOT / "run_synthetic_capture_bias.py",
                   "capture_functions": ROOT / "Utils/synthetic_capture_features.py"}
        hashes = {k: file_hash(p) for k, p in sources.items()}
        stage = output.parent / f".{output.name}.preparing-{uuid.uuid4().hex[:10]}"
        stage.mkdir()
        writers, bio_writer = {}, None
        start = time.monotonic()
        try:
            kinetics = load_K(paths["kinetics"])
            total_available = len(kinetics)
            selected = set(kinetics) if limit is None else set(sorted(kinetics)[:limit])
            sequences, partials = load_sequences(paths["sequences"], selected, kinetics)
            (stage / "bias_profile").mkdir()
            write_json(stage / "bias_profile/coefficients.json", coefficients)
            (stage / "design.yaml").write_text(yaml.safe_dump(design, sort_keys=False))
            (stage / "capture_design.yaml").write_text(yaml.safe_dump(capture, sort_keys=False))
            for key in ("kinetics", "occupancy"):
                (stage / paths[key].name).symlink_to(os.path.relpath(paths[key], output))
            datasets = [("artificial_tasep_ground_truth", "gt", None, None)]
            datasets.extend((f"artificial_tasep_{m['name']}_{lib['name']}",
                             f"tasep_{m['name']}_{lib['name']}", m, j)
                            for m in capture["mechanisms"] for j, lib in enumerate(capture["libraries"]))
            metadata = {b"study_id": STUDY_ID, b"post_capture_normalization": "none",
                        b"biological_source": "saved distinct TASEP occupancy replicas; K is reference only",
                        b"occupancy_scale": design["occupancy_scale"], b"alpha": design["nb2_alpha"],
                        b"positions": "legacy K/P-site support; terminal omitted, no appended zero",
                        b"replica_exposures": json.dumps(design["replica_exposures"])}
            for exposure in design["exposures"]:
                label = exposure_name(exposure)
                for name, *_ in datasets:
                    writers[exposure, name] = CountWriter(stage / label / f"{name}_psite_counts_{label}.parquet",
                                                         {**metadata, b"exposure": exposure})
            bio_writer = pq.ParquetWriter(stage / "biological_references.parquet", BIO_SCHEMA, compression="zstd")
            bio_rows, seen = [], set()
            summaries: dict[str, dict] = {}
            distinct, codon_count, zero_occupancy_positions, internal_stops = 0, 0, 0, 0
            for tid, raw in iter_occupancy_pairs(paths["occupancy"]):
                if tid not in selected:
                    continue
                if tid in seen or raw.shape != (2, len(kinetics[tid])):
                    raise ValueError(f"Duplicate or misaligned occupancy: {tid}")
                q = biological_profiles(raw, design["occupancy_scale"])
                dna = sequences.pop(tid)
                codons = [dna[i:i+3] for i in range(0, len(dna), 3)]
                features = fragment_features(codons, capture)
                captures = {m["name"]: capture_effects(features, m, capture, coefficients)[0]
                            for m in capture["mechanisms"]}
                bio_rows.append({"transcript_id": tid, "q_rep1": q[0].tolist(), "q_rep2": q[1].tolist(),
                                 "q_bar": q.mean(axis=0).tolist(), "raw_occupancy_means": raw.mean(axis=1).tolist(),
                                 "complete_fragment_mask": features["complete_fragment_mask"].tolist()})
                distinct += int(not np.array_equal(q[0], q[1]))
                zero_occupancy_positions += int((raw == 0).sum())
                internal_stops += int(any(c in {"TAA", "TAG", "TGA"} for c in codons))
                for name, prefix, mechanism, library in datasets:
                    c = np.ones(q.shape[1]) if mechanism is None else captures[mechanism["name"]][library]
                    for exposure in design["exposures"]:
                        mu = generating_means(q, c, exposure, design["replica_exposures"])
                        counts = [sample_counts(mu[r], design["nb2_alpha"],
                                  count_seed(design, name, capture["strength"], exposure, tid, r)) for r in (0, 1)]
                        writers[exposure, name].add(tid, prefix, *counts)
                        key = f"{exposure_name(exposure)}/{name}"
                        summary = summaries.setdefault(key, {"dataset": name, "exposure": exposure,
                            "expected_total_reads_by_replica": [0., 0.], "observed_total_reads_by_replica": [0, 0],
                            "expected_pre_capture_total_by_replica": [0., 0.],
                            "all_zero_pairs_retained": 0, "all_zero_replicas_retained": 0})
                        for r in (0, 1):
                            summary["expected_total_reads_by_replica"][r] += float(mu[r].sum())
                            summary["observed_total_reads_by_replica"][r] += int(counts[r].sum(dtype=np.int64))
                            summary["expected_pre_capture_total_by_replica"][r] += exposure * design["replica_exposures"][r] * float(q[r].sum())
                        summary["all_zero_pairs_retained"] += int(not any(x.any() for x in counts))
                        summary["all_zero_replicas_retained"] += sum(int(not x.any()) for x in counts)
                seen.add(tid)
                codon_count += q.shape[1]
                if len(seen) % flush_transcripts == 0:
                    for writer in writers.values():
                        writer.flush()
                    bio_writer.write_table(pa.Table.from_pylist(bio_rows, schema=BIO_SCHEMA))
                    bio_rows.clear()
                if len(seen) % 500 == 0:
                    print(f"[TASEP/capture] {len(seen):,}/{len(selected):,} transcripts; {time.monotonic()-start:.1f}s", flush=True)
            if seen != selected:
                raise ValueError(f"Missing TASEP profiles: {sorted(selected-seen)[:5]}")
            for writer in writers.values():
                writer.close()
            writers.clear()
            if bio_rows:
                bio_writer.write_table(pa.Table.from_pylist(bio_rows, schema=BIO_SCHEMA))
            bio_writer.close()
            bio_writer = None
            for summary in summaries.values():
                before = sum(summary["expected_pre_capture_total_by_replica"])
                after = sum(summary["expected_total_reads_by_replica"])
                summary["expected_retained_fraction"] = after / before if before > 0 else None
            write_json(stage / "yield_summary.json", summaries)
            if hashes != {k: file_hash(p) for k, p in sources.items()}:
                raise RuntimeError("Generation inputs changed during execution")
            (stage / "README.txt").write_text(
                "TASEP replicas multiplied by saved physical capture; no post-capture normalization.\n"
                "K is reference only. q replicas and q_bar are in biological_references.parquet.\n"
                "exposure_* names are INCOMING exposures, not fixed outgoing read depths.\n"
                "See Docs/TODO/RiboUnmix_synthetic_tasep_capture_data_manual.html in the repository.\n"
                "K and raw occupancy links require the original Synthetic_data directory.\n"
                "Old K-normalized experiment adapters/oracles must not be used unchanged.\n")
            result = {"complete": True, "study_id": STUDY_ID,
                "created_at": datetime.now(timezone.utc).isoformat(), "runtime_seconds": time.monotonic()-start,
                "command": sys.argv, "transcripts": len(seen), "available_K_transcripts": total_available,
                "smoke_only": len(seen) < total_available, "codon_positions": codon_count,
                "datasets": [row[0] for row in datasets], "count_files": len(datasets)*len(design["exposures"]),
                "occupancy_scale": design["occupancy_scale"], "post_capture_normalization": False,
                "exposures": design["exposures"], "replica_exposures": design["replica_exposures"],
                "count_seed": design["count_seed"], "nb2_alpha": design["nb2_alpha"],
                "transcripts_with_distinct_biological_replicas": distinct,
                "zero_occupancy_positions_retained": zero_occupancy_positions,
                "partial_terminal_records": partials, "internal_stop_transcripts_retained": internal_stops,
                "source_paths": {k: str(v) for k, v in sources.items()}, "source_sha256": hashes,
                "output_sha256": {str(p.relative_to(stage)): file_hash(p) for p in sorted(stage.rglob("*")) if p.is_file()},
                "software": {"python": platform.python_version(), "numpy": np.__version__,
                             "pyarrow": pa.__version__, "scipy": scipy.__version__, "yaml": yaml.__version__},
                "limitations": ["Saved TASEP recordings reused; no new traffic simulation or kinetic parameters inferred.",
                    "Same two biological realizations paired across capture mechanisms and libraries, not 32 independent biological samples.",
                    "Constructed capture efficiencies, not calibrated wet-lab protocols.",
                    "K and occupancy are distinct reference targets; better K recovery is not guaranteed.",
                    "Conditional NB2 noise is in addition to finite-trajectory TASEP variability.",
                    "Raw generation only: no preprocessing, train/test resplitting or model training."]}
            write_json(stage / "manifest.json", result)
            stage.rename(output)
            print(f"[TASEP/capture] Complete: {len(seen):,} transcripts, {result['count_files']} count tables -> {output}", flush=True)
            return result
        except BaseException as exc:
            for writer in writers.values():
                writer.close()
            if bio_writer is not None:
                bio_writer.close()
            write_json(stage / "generation_failed.json", {"complete": False, "error": str(exc)})
            print(f"[TASEP/capture] Incomplete stage preserved: {stage}", file=sys.stderr, flush=True)
            raise


def verify(root: Path = DEFAULT_OUTPUT, check_sources: bool = True) -> dict:
    """Verify generated hashes and row counts without re-sampling counts."""
    manifest = json.loads((root / "manifest.json").read_text())
    if not manifest["complete"] or manifest["study_id"] != STUDY_ID or manifest["post_capture_normalization"]:
        raise ValueError("Not a complete unnormalized TASEP capture collection")
    for name, digest in manifest["output_sha256"].items():
        if file_hash(root / name) != digest:
            raise ValueError(f"Changed output: {name}")
        if "_psite_counts_" in name or name == "biological_references.parquet":
            expected = manifest["transcripts"] * (3 if "_psite_counts_" in name else 1)
            with pq.ParquetFile(root / name) as source:
                if source.metadata.num_rows != expected:
                    raise ValueError(f"Wrong row count: {name}")
    if check_sources:
        for key, path in manifest["source_paths"].items():
            if file_hash(path) != manifest["source_sha256"][key]:
                raise ValueError(f"Changed source: {key}")
    print(f"[TASEP/capture] Verified {manifest['count_files']} count tables, biological references and hashes", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "verify"])
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-transcripts", type=int)
    parser.add_argument("--flush-transcripts", type=int, default=128)
    parser.add_argument("--outputs-only", action="store_true", help="Verify outputs without requiring the original source paths")
    args = parser.parse_args()
    if args.action == "prepare":
        if args.outputs_only:
            parser.error("--outputs-only is for verification")
        prepare(args.design, args.output_root, args.max_transcripts, args.flush_transcripts)
    else:
        if args.max_transcripts is not None:
            parser.error("--max-transcripts is for preparation")
        verify(args.output_root.resolve(), not args.outputs_only)


if __name__ == "__main__":
    main()
