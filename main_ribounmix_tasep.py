#!/usr/bin/env python3
"""Train one prepared RiboUnmix v2 experiment; export the selected test fit."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import lightning as pl
from lightning.pytorch.callbacks import BasePredictionWriter, EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from omegaconf import OmegaConf
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml

from Models.RiboUnmix import RiboUnmix
from Models.RiboUnmixLightningModule import RiboUnmixLightningModule
from Utils.ribounmix_data import RiboUnmixBatchAdapter
from main_ribounmix_multidataset import (
    make_datamodule,
    print_grouped_optimizer_batch_plan,
    resolve_gamma_reference_panel,
    resolve_training_grouped_optimizer_batching,
    save_grouped_optimizer_batch_manifest,
)


class PredictionWriter(BasePredictionWriter):
    """Stream predictions, with an atomic final filename after successful export."""
    def __init__(self, path: Path):
        super().__init__(write_interval="batch")
        self.path, self.partial, self.writer = path, path.with_suffix(".partial.parquet"), None
        self.rows = 0

    def write_on_batch_end(self, trainer, pl_module, prediction, batch_indices, batch, batch_idx, dataloader_idx):
        table = pa.Table.from_pylist(prediction)
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.partial, table.schema, compression="zstd")
        self.writer.write_table(table)
        self.rows += table.num_rows

    def on_predict_end(self, trainer, pl_module):
        if self.writer is None:
            raise RuntimeError("No v2 predictions were exported")
        self.writer.close()
        self.writer = None
        self.partial.replace(self.path)
        print(f"[v2 export] {self.rows} transcript-library rows -> {self.path}", flush=True)


def train(config_path: Path, *, resume: Path | None = None, cpu: bool = False, smoke: bool = False):
    config = yaml.safe_load(config_path.read_text())
    cfg = OmegaConf.create(config)
    pl.seed_everything(int(config["experiment"]["seed"]), workers=True)
    if cpu:
        torch.set_num_threads(2)
    folds = json.loads(Path(config["v2_data"]["folds_path"]).read_text())
    names = list(config["experiment"]["dataset"])
    encoding = yaml.safe_load(Path(config["paths"]["encodings"]["datasets"]).read_text())
    enc = {k: yaml.safe_load(Path(v).read_text()) for k, v in config["paths"]["encodings"].items() if k != "datasets"}
    ref = resolve_gamma_reference_panel(cfg=cfg, experiment_datasets=names, dataset_encoding=encoding)
    model = RiboUnmix(model_configs=config["model"], selected_dataset_names=ref["selected_names"],
        selected_dataset_ids=ref["selected_ids"], reference_dataset_names=ref["reference_names"],
        reference_dataset_ids=ref["reference_ids"], reference_dataset_quality_weights=ref["reference_quality"],
        nt_encoding=enc["nt"], codon_encoding=enc["codon"], codon_to_aa_encoding=enc["codon_to_aa"], aa_encoding=enc["aa"])
    generator = yaml.safe_load(Path(config["v2_data"]["capture_design"]).read_text())
    coefficients = json.loads(Path(config["v2_data"]["capture_coefficients"]).read_text())
    adapter = RiboUnmixBatchAdapter(enc["codon"], encoding, generator, coefficients,
        config["v2_data"]["panel"], support=config["v2_data"]["support"],
        known_capture=model.correction_mode == "known_capture")
    if config["v2_data"].get("loader") == "tasep_zero_safe":
        from Utils.ribounmix_tasep_data import TasepCaptureDataModule
        dm = TasepCaptureDataModule(config, folds)
    else:
        dm = make_datamodule(cfg=cfg, datasets_paths=list(config["dataset_config"]["dataset_path"].values()),
            train_fold=folds["train"], val_fold=folds["validation"], predict_fold=folds["test"], seed=config["experiment"]["seed"])
    if cpu:
        dm.num_workers = 0
    grouped_statistics, grouped_plan = resolve_training_grouped_optimizer_batching(
        cfg=cfg,
        datamodule=dm,
    )
    # The resolver is authoritative for Trainer accumulation and its resolved
    # plan must also reach the module/checkpoint provenance.
    config = OmegaConf.to_container(cfg, resolve=True)
    module = RiboUnmixLightningModule(model, config, adapter)
    if grouped_statistics is not None and grouped_plan is not None:
        print_grouped_optimizer_batch_plan(
            selected_datasets=names,
            statistics=grouped_statistics,
            plan=grouped_plan,
        )
        grouped_manifest = Path(config["paths"]["results"]) / "grouped_optimizer_batch_plan.json"
        save_grouped_optimizer_batch_manifest(
            output_path=grouped_manifest,
            statistics=grouped_statistics,
            plan=grouped_plan,
            selected_datasets=names,
        )
        module.configure_grouped_optimizer_batch_logging(
            plan={
                **grouped_plan.to_dict(),
                "batch_statistics": grouped_statistics.to_dict(),
            },
            enabled=bool(
                config["training"]["grouped_optimizer_batch"].get(
                    "log_batch_structure", True
                )
            ),
        )
    checkpoint_dir = Path(config["paths"]["checkpoints"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = ModelCheckpoint(dirpath=checkpoint_dir, filename="best-{epoch:03d}-{val_nb_crossreplica:.5f}",
        monitor="val_nb_crossreplica", mode="min", save_top_k=1, save_last=True)
    stopper = EarlyStopping(monitor="val_nb_crossreplica", mode="min", patience=int(config["callbacks"]["early_stopping_patience"]))
    output = Path(config["paths"]["results"])
    output.mkdir(parents=True, exist_ok=True)
    writer = PredictionWriter(output / "test_predictions.parquet")
    execution = config.get("training", {}).get("execution_microbatching", {})
    execution_enabled = bool(execution.get("enabled", False))
    trainer = pl.Trainer(accelerator="cpu" if cpu else config["trainer"]["accelerator"], devices=1,
        precision="32-true" if cpu else config["trainer"]["precision"],
        max_epochs=int(config["trainer"]["max_epochs"]),
        accumulate_grad_batches=int(config["trainer"]["accumulate_grad_batches"]),
        # Manual execution accumulation clips once at the logical optimizer
        # boundary inside the module. Lightning clipping is automatic-mode only.
        gradient_clip_val=None if execution_enabled else float(config["trainer"]["gradient_clip_val"]),
        log_every_n_steps=int(config["trainer"]["log_every_n_steps"]),
        enable_progress_bar=bool(config["trainer"].get("enable_progress_bar", False)),
        use_distributed_sampler=False, num_sanity_val_steps=1,
        limit_train_batches=2 if smoke else 1.0, limit_val_batches=2 if smoke else 1.0,
        logger=CSVLogger(config["paths"]["logs"], name="v2", version=""),
        callbacks=[checkpoint, stopper, writer])
    print(f"[v2 start] {config['name']} | amplitude={model.amplitude_mode} | correction={model.correction_mode} "
          f"| reference_gauge={model.reference_gauge} (tau={model.reference_power_tau:g}) "
          f"| shape_orthogonalization={model.shape_orthogonalization} "
          f"| support={config['v2_data']['support']} | seed=42 "
          f"| batch_size={config['data']['batch_size']} transcripts "
          f"| execution_microbatching={execution_enabled} "
          f"| accumulate_grad_batches={config['trainer']['accumulate_grad_batches']}", flush=True)
    trainer.fit(module, datamodule=dm, ckpt_path=str(resume) if resume else None)
    if not checkpoint.best_model_path:
        raise RuntimeError("No checkpoint was selected by validation")
    trainer.predict(module, datamodule=dm, ckpt_path=checkpoint.best_model_path, return_predictions=False)
    (output / "training_summary.json").write_text(json.dumps({
        "model_version": "RiboUnmix", "formulation": model.FORMULATION,
        "reference_gauge": model.reference_gauge,
        "reference_power_tau": model.reference_power_tau,
        "shape_orthogonalization": model.shape_orthogonalization,
        "batch_size": config["data"]["batch_size"], "batch_size_unit": "distinct_transcripts",
        "selected_dataset_count": len(names),
        "accumulate_grad_batches": config["trainer"]["accumulate_grad_batches"],
        "grouped_optimizer_batch": config["training"]["grouped_optimizer_batch"],
        "execution_microbatching": execution,
        "selected_checkpoint": checkpoint.best_model_path,
        "selection_metric": "val_nb_crossreplica", "selected_score": float(checkpoint.best_model_score),
        "test_prediction_rows": writer.rows, "smoke": smoke}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    train(args.config.resolve(), resume=args.resume, cpu=args.cpu, smoke=args.smoke)


if __name__ == "__main__":
    main()
