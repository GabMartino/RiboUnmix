"""Read saved TASEP capture replicas without materializing another dataset.

Each source Parquet stores three consecutive rows per transcript: two raw
integer-count replicas and their arithmetic mean. The v2 training loader and
pooling evaluator use the same validation and float32 conversion that the
historical prepared-pair writer used.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path

import numpy as np

from analyses.analyze_synthetic_capture_pooling import triplet_rows


def iter_selected_source_triplets(
    path: Path | str,
    transcript_ids: set[str],
    lengths: Mapping[str, int],
) -> Iterator[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """Yield validated ``(ID, replica 1, replica 2, mean)`` for one cohort.

    Replicas are returned as int32 and the exact saved mean as float32, which
    matches the old prepared-pair schema. All requested transcripts must occur
    exactly once; additional source transcripts are ignored after row-order
    validation by :func:`triplet_rows`.
    """
    if not transcript_ids or not transcript_ids <= lengths.keys():
        raise ValueError("Source count cohort is empty or lacks transcript lengths")
    seen: set[str] = set()
    for tid, (a, b, saved_mean) in triplet_rows(Path(path), "rib_profile"):
        if tid not in transcript_ids:
            continue
        if tid in seen:
            raise ValueError(f"Duplicate source count transcript: {tid}")
        seen.add(tid)
        expected_shape = (int(lengths[tid]),)
        if any(v.shape != expected_shape for v in (a, b, saved_mean)):
            raise ValueError(f"Source count/sequence length mismatch: {tid}")
        if any(
            not np.isfinite(v).all() or np.any(v < 0)
            or np.any(v != np.floor(v)) or np.any(v > 2**23)
            for v in (a, b)
        ):
            raise ValueError(f"Invalid integer source count: {tid}")
        if not np.array_equal(saved_mean, (a + b) / 2):
            raise ValueError(f"Saved source mean differs from its replicas: {tid}")
        mean32 = saved_mean.astype(np.float32)
        if not np.array_equal(saved_mean, mean32):
            raise ValueError(f"Source mean is not exactly representable as float32: {tid}")
        yield tid, a.astype(np.int32), b.astype(np.int32), mean32
    if seen != transcript_ids:
        raise ValueError(
            f"Source count cohort incomplete: {len(seen)}/{len(transcript_ids)} "
            f"transcripts in {path}"
        )
