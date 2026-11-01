"""V2-only complete-panel loader: keep valid zero-count NB observations.

The legacy datamodule's positive-count filter is intentionally untouched.
This loader reuses its compact sequence encoding, collation and atomic
transcript sampler, but validates/retains all saved synthetic pair rows.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import lightning as pl
import numpy as np
import pyarrow.parquet as pq
from torch.utils.data import DataLoader
import yaml

from Dataloaders.RiboUnmixMultiDataset.RiboUnmixMultiDataset import RiboUnmixMultiDataset
from Dataloaders.RiboUnmixMultiDataset.RiboUnmixMultiDatasetDataModule import TranscriptGroupedMultiDatasetBatchSampler
from Utils.ribounmix_v2_source_counts import iter_selected_source_triplets


class TasepCaptureV2DataModule(pl.LightningDataModule):
    """Complete panels with ``batch_size`` distinct transcripts per logical batch.

    All D dataset rows for a transcript are atomic. A full logical batch has
    ``batch_size * D`` pair rows. Optional execution chunks only limit one
    forward/backward pass; they never split a transcript panel or change the
    logical objective. A separate grouped-batch resolver decides how many
    logical batches form an optimizer update. Both replicas remain inside each
    pair row. The final logical batch may be smaller. One single-GPU fit;
    counts cannot become model input features.
    """

    def __init__(self, config: dict, folds: dict[str, list[str]]):
        super().__init__()
        self.config, self.folds = config, folds
        self.num_workers = int(config["data"]["num_workers"])
        self.transcript_batch_size = config["data"]["batch_size"]
        if type(self.transcript_batch_size) is not int or self.transcript_batch_size < 1:
            raise ValueError("data.batch_size must be a positive integer number of distinct transcripts")
        execution = config.get("training", {}).get("execution_microbatching", {})
        self.execution_microbatching = bool(execution.get("enabled", False))
        self.execution_max_groups = execution.get("max_transcript_groups_per_forward")
        self.execution_max_pair_rows = execution.get("max_pair_rows_per_forward")
        self.execution_max_tokens = execution.get("max_padded_codon_tokens_per_forward")
        if self.execution_microbatching and all(value is None for value in (
                self.execution_max_groups, self.execution_max_pair_rows,
                self.execution_max_tokens)):
            raise ValueError(
                "Execution microbatching requires at least one explicit forward-pass limit"
            )
        self.datasets = {}

    def setup(self, stage: str | None = None) -> None:
        if self.datasets:
            return
        cfg = self.config
        names = cfg["experiment"]["dataset"]
        if not names or len(names) != len(set(names)) or set(cfg["dataset_config"]["dataset_path"]) != set(names):
            raise ValueError("Complete-panel batching requires exactly the selected unique datasets")
        ids = set().union(*map(set, self.folds.values()))
        features = {k: v for k, v in cfg["model"].get("additional_sequence_features", {}).items()
                    if v.get("route", "none") != "none"}
        seq = pq.read_table(cfg["paths"]["sequences_path"],
                            columns=["transcript_id", "codons", "conserved_stalling_sites", *features]).to_pylist()
        if len(seq) != len(ids) or {r["transcript_id"] for r in seq} != ids:
            raise ValueError("Sequence cohort differs from frozen folds")
        lengths = np.asarray([len(r["codons"]) for r in seq], dtype=np.int32)
        length_by_id = dict(zip([r["transcript_id"] for r in seq], lengths, strict=True))
        data = {"transcript_id": [r["transcript_id"] for r in seq], "ref": [r["codons"] for r in seq],
                "sequence_representation": "codon_tokens", "css": [r["conserved_stalling_sites"] for r in seq],
                "lengths": lengths, "ribo_profiles": defaultdict(dict), "ribo_replicas": defaultdict(dict),
                "sequence_features": {k: [r[k] for r in seq] for k in features},
                "datasets_names": cfg["experiment"]["dataset"]}
        count_format = cfg.get("v2_data", {}).get("count_format", "prepared_pairs")
        if count_format not in {"source_triplets", "prepared_pairs"}:
            raise ValueError(f"Unknown v2 count format: {count_format}")
        for name, path in cfg["dataset_config"]["dataset_path"].items():
            if count_format == "source_triplets":
                for tid, a, b, consensus in iter_selected_source_triplets(path, ids, length_by_id):
                    data["ribo_profiles"][tid][name] = consensus
                    data["ribo_replicas"][tid][name] = np.stack((a, b)).astype(np.float32)
                continue
            seen = set()
            for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
                for row in batch.to_pylist():
                    tid = row["id"]
                    if tid in seen or tid not in ids:
                        raise ValueError("Duplicate/unexpected prepared count row")
                    seen.add(tid)
                    y = np.asarray(row["ribo_cds_replicas"], dtype=np.float32)
                    consensus = np.asarray(row["ribo"], dtype=np.float32)
                    if y.shape != (2, length_by_id[tid]) or consensus.shape != (length_by_id[tid],):
                        raise ValueError("Replica/sequence length mismatch")
                    if not np.isfinite(y).all() or np.any(y < 0) or np.any(y != np.floor(y)):
                        raise ValueError("Malformed raw count replicas")
                    if not np.array_equal(consensus, y.mean(0)):
                        raise ValueError("Consensus is not the exact saved replica average")
                    data["ribo_profiles"][tid][name] = consensus
                    data["ribo_replicas"][tid][name] = y
            if seen != ids:
                raise ValueError("Prepared library misses frozen transcript IDs")
        enc = {k: yaml.safe_load(Path(v).read_text()) for k, v in cfg["paths"]["encodings"].items()}
        for fold, tids in self.folds.items():
            self.datasets[fold] = RiboUnmixMultiDataset(data=data, lengths=lengths, transcripts_ids=tids,
                nt_encoding=enc["nt"], codon_to_aa_encoding=enc["codon_to_aa"], codon_encoding=enc["codon"],
                aa_encoding=enc["aa"], datasets_encoding=enc["datasets"], additional_sequence_features=features)
        print(f"[v2 data] complete panels including all-zero pairs; folds="
              f"{ {k: len(v) for k, v in self.folds.items()} }; unit loss weights", flush=True)
        print(f"[v2 batching] logical batch={self.transcript_batch_size} distinct transcripts; "
              f"{len(names)} datasets; {self.transcript_batch_size * len(names)} pair rows "
              "before execution splitting; 2 replicas per row", flush=True)
        if self.execution_microbatching:
            print("[v2 batching] memory-only execution limits: "
                  f"groups={self.execution_max_groups}, "
                  f"pair_rows={self.execution_max_pair_rows}, "
                  f"padded_codon_tokens={self.execution_max_tokens}; "
                  "chunks do not alter the grouped optimizer target", flush=True)

    def _batch_sampler(
        self,
        fold: str,
        *,
        epoch: int,
    ) -> TranscriptGroupedMultiDatasetBatchSampler:
        """Build the sampler whose *logical* batches define optimizer semantics.

        Execution splitting is configured on the sampler, but its previewed
        statistics are deliberately computed from the unsplit logical plan.
        Consequently a four-transcript GPU chunk in an all-16 panel is never
        misreported as a four-transcript optimizer batch.
        """
        ds = self.datasets[fold]
        training = fold == "train"
        return TranscriptGroupedMultiDatasetBatchSampler(
            flat_transcript_ids=ds.flat_transcript_ids, flat_dataset_ids=ds.flat_dataset_ids,
            considered_transcript_ids=self.folds[fold], lengths=ds.flat_lengths,
            batch_size=self.transcript_batch_size, seed=42 + (int(epoch) if training else 0),
            require_multidataset=True, minimum_distinct_datasets=len(self.config["experiment"]["dataset"]),
            shuffle_batches=training, sort_by_length=True, num_replicas=1, rank=0,
            execution_microbatch_max_transcript_groups=(
                self.execution_max_groups if self.execution_microbatching else None),
            execution_microbatch_max_pair_rows=(
                self.execution_max_pair_rows if self.execution_microbatching else None),
            execution_microbatch_max_padded_codon_tokens=(
                self.execution_max_tokens if self.execution_microbatching else None))

    def preview_train_grouped_batch_statistics(self, iteration_index: int = 0):
        """Preview the train logical-batch plan without consuming sampler state."""
        self.setup("fit")
        # Match epoch zero, which is the established resolver convention. The
        # preview API remains explicit so callers cannot accidentally inspect
        # already execution-split DataLoader batches.
        sampler = self._batch_sampler("train", epoch=0)
        return sampler.preview_epoch_batch_statistics(
            iteration_index=int(iteration_index)
        )

    def _loader(self, fold: str) -> DataLoader:
        ds = self.datasets[fold]
        training = fold == "train"
        epoch = self.trainer.current_epoch if self.trainer is not None else 0
        sampler = self._batch_sampler(fold, epoch=int(epoch))
        workers = (self.num_workers if fold in {"train", "validation"}
                   else int(self.config["data"].get("predict_num_workers", 0)))
        kwargs = {"multiprocessing_context": "spawn", "prefetch_factor": 2} if workers else {}
        return DataLoader(ds, batch_sampler=sampler, collate_fn=ds.collate_fn,
                          num_workers=workers, pin_memory=True, **kwargs)

    def train_dataloader(self) -> DataLoader:
        return self._loader("train")

    def val_dataloader(self) -> DataLoader:
        return self._loader("validation")

    def predict_dataloader(self) -> DataLoader:
        return self._loader("test")
