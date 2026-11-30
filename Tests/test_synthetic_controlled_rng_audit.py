"""Streaming count-stream audit tests on tiny prepared synthetic files."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from analyses.audit_synthetic_controlled_rng import audit


class ControlledRNGAuditTests(unittest.TestCase):
    def test_prepared_streams_are_aligned_and_all_four_replica_pairs_reported(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary) / "campaign"
            root.mkdir()
            (root / "experiment_manifest.json").write_text(json.dumps({
                "study_id": "synthetic_controlled_bias_v1", "nb2_alpha": 0.1,
                "nominal_reads_per_codon": 2.0,
                "eligibility": {"eligible_transcripts": 2},
                "tasks": [{"regime": "no_bias"}],
            }))
            folder = root / "data/no_bias"
            folder.mkdir(parents=True)
            tids = ("tx1", "tx2")
            pq.write_table(pa.Table.from_pylist([
                {"transcript_id": tid, "q_bar": [0.5, 1.0, 1.5],
                 "log_b_A": [0.0] * 3, "log_b_B": [0.0] * 3}
                for tid in tids
            ]), folder / "oracle.parquet")
            for dataset in ("controlled_A", "controlled_B"):
                pq.write_table(pa.Table.from_pylist([
                    {"id": tid, "ribo": [1.5, 2.5, 3.5, 0.0],
                     "ribo_cds_replicas": [[1, 2, 3, 0], [2, 3, 4, 0]],
                     "replica_ids": ["rep1", "rep2"]}
                    for tid in tids
                ]), folder / f"{dataset}.parquet")
            output = Path(temporary) / "audit"
            manifest = audit(root, output)
            self.assertEqual(manifest["transcripts_by_regime"], {"no_bias": 2})
            with (output / "per_transcript.csv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 8)
            self.assertEqual({int(row["n_jointly_unbiased"]) for row in rows}, {3})
            self.assertTrue((output / "summary.csv").is_file())


if __name__ == "__main__":
    unittest.main()
