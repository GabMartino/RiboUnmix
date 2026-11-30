"""Contracts for TASEP biology plus unnormalized physical capture."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from run_synthetic_capture_bias import DEFAULT_DESIGN as CAPTURE_DESIGN, write_json
from run_synthetic_tasep_capture_bias import (
    STUDY_ID, biological_profiles, count_seed, exposure_name, generating_means,
    iter_occupancy_pairs, load_design, prepare, sample_counts, verify,
)
from Utils.synthetic_capture_features import capture_effects, fragment_features, make_coefficients


class TasepCaptureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.raw = np.array([[.01, .03, .02], [.04, .01, .02]])

    def test_constant_capture_changes_yield_without_changing_shape(self) -> None:
        q = biological_profiles(self.raw, "mean_one_before_capture")
        np.testing.assert_allclose(q.mean(axis=1), 1.)
        before = generating_means(q, np.ones(3), 20., [1., 1.])
        after = generating_means(q, np.full(3, .5), 20., [1., 1.])
        np.testing.assert_allclose(after, before / 2)
        np.testing.assert_allclose(after.mean(axis=1), 10.)

    def test_raw_occupancy_and_replica_exposures_are_preserved(self) -> None:
        q = biological_profiles(self.raw, "raw_occupancy")
        np.testing.assert_array_equal(q, self.raw)
        c = np.array([.1, .8, .4])
        actual = generating_means(q, c, 2000., [1., 3.])
        np.testing.assert_allclose(actual[0], 2000 * self.raw[0] * c)
        np.testing.assert_allclose(actual[1], 6000 * self.raw[1] * c)
        self.assertFalse(np.isclose(actual[0].sum(), actual[1].sum()))

    def test_zero_occupancy_is_not_pseudocounted(self) -> None:
        q = biological_profiles(np.array([[0., .2], [0., .1]]), "mean_one_before_capture")
        np.testing.assert_array_equal(q[:, 0], 0.)
        np.testing.assert_array_equal(sample_counts(np.zeros(20), .1, 42), 0)
        np.testing.assert_array_equal(biological_profiles(np.zeros((2, 3)), "raw_occupancy"), 0.)
        with self.assertRaisesRegex(ValueError, "zero-occupancy"):
            biological_profiles(np.zeros((2, 3)), "mean_one_before_capture")
        with self.assertRaises(ValueError):
            biological_profiles(-self.raw, "raw_occupancy")

    def test_nb2_noise_is_conditional_on_each_mean(self) -> None:
        for mean, seed in [(2., 42), (8., 43)]:
            draws = sample_counts(np.full(150_000, mean), .1, seed)
            self.assertLess(abs(draws.mean() - mean), .04)
            self.assertLess(abs(draws.var() - (mean + .1 * mean**2)), .2)

    def make_fixture(self, root: Path, scale: str = "mean_one_before_capture") -> tuple[Path, dict, dict, list, list]:
        capture = yaml.safe_load(CAPTURE_DESIGN.read_text())
        sequences, targets, occupancies = [], [], []
        for j in range(4):
            codons = (["ATG", "GCC", "AAC", "TTC", "CGA", "GGT", "AAA"] * 4)[:20+j]
            tid, n = f"tx{j}", len(codons)
            k = np.linspace(1, 4, n)**2
            targets.append({"transcript_id": tid, "sample": "kinetics_target", "rib_profile": (k/k.mean()).tolist()})
            sequences.append({"transcript_id": tid, "codons": codons + (["TA"] if j == 3 else ["TAA"])})
            # Distinct shapes, both unrelated to K, and different raw mean density.
            for r in (0, 1):
                values = .001 * (np.arange(n) % (r+3) + 1.) * (r+1)
                values[0] = 0.
                occupancies.append({"transcript_id": tid, "sample": f"replicate_{r+1}_mean_psite_occupancy",
                                    "rib_profile": values.tolist()})
        for name, data in [("K", targets), ("seq", sequences), ("occupancy", occupancies)]:
            pq.write_table(pa.Table.from_pylist(data), root / f"{name}.parquet")
        capture["inputs"] = {"kinetics": str(root / "K.parquet"), "sequences": str(root / "seq.parquet")}
        (root / "capture.yaml").write_text(yaml.safe_dump(capture))
        coefficients = make_coefficients(capture, capture["feature_frequencies"])
        write_json(root / "coefficients.json", coefficients)
        design = {"study_id": STUDY_ID, "capture_design": str(root / "capture.yaml"),
                  "capture_coefficients": str(root / "coefficients.json"),
                  "occupancy_replicates": str(root / "occupancy.parquet"),
                  "occupancy_scale": scale, "exposures": [2.0], "replica_exposures": [1., 3.],
                  "nb2_alpha": .1, "count_seed": 42}
        path = root / "design.yaml"
        path.write_text(yaml.safe_dump(design))
        return path, design, capture, sequences, occupancies

    def test_exports_use_distinct_TASEP_replicas_not_K_or_consensus(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path, design, capture, seq, occ = self.make_fixture(root)
            manifest = prepare(path, root / "full", flush_transcripts=2)
            verify(root / "full")
            self.assertFalse(manifest["smoke_only"])
            self.assertFalse(manifest["post_capture_normalization"])
            self.assertEqual(manifest["count_files"], 17)
            self.assertEqual(manifest["transcripts_with_distinct_biological_replicas"], 4)
            self.assertEqual(manifest["zero_occupancy_positions_retained"], 8)
            self.assertEqual(manifest["partial_terminal_records"], [{"transcript_id": "tx3", "omitted_terminal_fragment": "TA"}])
            self.assertTrue((root / "full/K.parquet").is_symlink())
            self.assertTrue((root / "full/occupancy.parquet").is_symlink())
            truth = pq.read_table(root / "full/biological_references.parquet").to_pylist()[0]
            raw = np.array([row["rib_profile"] for row in occ[:2]])
            q = raw / raw.mean(axis=1, keepdims=True)
            np.testing.assert_array_equal(truth["q_rep1"], q[0])
            np.testing.assert_array_equal(truth["q_rep2"], q[1])
            np.testing.assert_array_equal(truth["q_bar"], q.mean(axis=0))
            features = fragment_features(seq[0]["codons"][:-1], capture)
            coefficients = make_coefficients(capture, capture["feature_frequencies"])
            c, _ = capture_effects(features, capture["mechanisms"][0], capture, coefficients)
            name = "artificial_tasep_proposal1_end_motifs_capture_A1"
            label = exposure_name(2.0)
            file = root / "full" / label / f"{name}_psite_counts_{label}.parquet"
            rows = pq.read_table(file).to_pylist()[:3]
            for r in (0, 1):
                # Direct independent replay of the sampling equation, not its helper.
                mu = 2.0 * design["replica_exposures"][r] * q[r] * c[0]
                seed = count_seed(design, name, capture["strength"], 2.0, "tx0", r)
                expected = np.random.Generator(np.random.PCG64(seed)).negative_binomial(10, 10/(10+mu))
                np.testing.assert_array_equal(rows[r]["rib_profile"], expected)
            np.testing.assert_array_equal(rows[2]["rib_profile"],
                (np.array(rows[0]["rib_profile"])+rows[1]["rib_profile"])/2)
            self.assertEqual(pq.ParquetFile(file).schema_arrow.metadata[b"post_capture_normalization"], b"none")
            with self.assertRaises(FileExistsError):
                prepare(path, root / "full")

    def test_subset_and_batch_size_do_not_change_draws(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path, *_ = self.make_fixture(root, "raw_occupancy")
            prepare(path, root / "full", flush_transcripts=3)
            subset = prepare(path, root / "subset", limit=2, flush_transcripts=1)
            self.assertTrue(subset["smoke_only"])
            for file in (root / "subset/exposure_2").glob("*.parquet"):
                full = pq.read_table(root / "full/exposure_2" / file.name).to_pylist()
                self.assertEqual(pq.read_table(file).to_pylist(), [r for r in full if r["transcript_id"] in {"tx0", "tx1"}])

    def test_missing_replica_is_rejected_and_no_complete_directory_appears(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path, _, _, _, occ = self.make_fixture(root)
            pq.write_table(pa.Table.from_pylist(occ[:-1]), root / "occupancy.parquet")
            with self.assertRaisesRegex(ValueError, "Missing occupancy replica"):
                prepare(path, root / "bad")
            self.assertFalse((root / "bad").exists())
            self.assertEqual(len(list(root.glob(".bad.preparing-*/generation_failed.json"))), 1)

    def test_duplicate_role_and_changed_coefficients_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path, _, _, _, occ = self.make_fixture(root)
            pq.write_table(pa.Table.from_pylist([occ[0], occ[0]]), root / "occupancy.parquet")
            with self.assertRaisesRegex(ValueError, "duplicate occupancy role"):
                list(iter_occupancy_pairs(root / "occupancy.parquet"))
            write_json(root / "coefficients.json", {"wrong": True})
            with self.assertRaisesRegex(ValueError, "coefficients do not match"):
                load_design(path)


if __name__ == "__main__":
    unittest.main()
