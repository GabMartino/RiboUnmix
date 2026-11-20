# RiboUnmix

**Learn a shared ribosome profile while accounting for dataset-specific effects.**

Ribosome profiling experiments can give different signals for the same coding
sequence. RiboUnmix models those observations with a shared, sequence-based
profile and a positive correction for each dataset. It is a research framework
built with PyTorch, Lightning, and Hydra.

![RiboUnmix model overview: independent shared and dataset branches combine in a negative-binomial observation model.](Docs/assets/ribounmix_overview.svg)

[Try the notebook](notebooks/01_model_checks_and_predictions.ipynb) ·
[Explore the analyses](analyses/README.md) ·
[Training configuration](config/config_ribounmix_multidataset.yaml) ·
[Repository alignment](Docs/repository_alignment.md)

## Start here

| You want to… | Start with… | What you need |
|---|---|---|
| Understand the model and check that it runs | [CPU notebook](notebooks/01_model_checks_and_predictions.ipynb) | Python environment; no external data or checkpoint |
| Inspect a trained prediction | Optional prediction section of the notebook | A saved prediction Parquet file |
| Train across Ribo-seq datasets | `main_ribounmix_multidataset.py` | Prepared sequence and replica-profile tables |
| Train a single-organism benchmark | `main_ribounmix_benchmarking.py` | The corresponding CDS and weighted profile tables |
| Reproduce experiment figures | [Analysis index](analyses/README.md) | The experiment's saved outputs and manifests |

## Try it on your laptop

The core notebook uses a small instance of the real model and generated inputs.
It checks normalization, masking, reference centering, target scaling, and finite
gradients. Its random-weight predictions are explicitly labeled; they are not
evidence of trained performance.

Python **3.12** is the environment used for the checks in this checkout.
From a complete source checkout:

```bash
git clone https://github.com/GabMartino/RiboUnmix.git
cd RiboUnmix
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# CPU build for the walkthrough. For GPU training, choose the matching wheel.
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-notebooks.txt
python -m ipykernel install --sys-prefix --name ribounmix --display-name "Python 3 (RiboUnmix)"
jupyter lab notebooks/01_model_checks_and_predictions.ipynb
```

Select **Python 3 (RiboUnmix)**, then **Restart Kernel → Run All**. For saved
results, set `PREDICTION_PATH` or `ABLATION_TABLE_DIR` near the top of the notebook.
The default run skips those optional sections.

For CUDA or ROCm, use the appropriate build from the
[PyTorch installation guide](https://pytorch.org/get-started/locally/), keeping
the project version pinned. Jupyter's installation options are documented
[here](https://jupyter.org/install). Training without notebook tools needs only
`requirements.txt`.

## What is being learned?

For transcript `t`, dataset `d`, and valid codon `i`:

| Quantity | Meaning |
|---|---|
| `L_bio[t, i]` | Positive shared profile from sequence; normalized to mean one |
| `gamma[d, t, i]` | Positive dataset-conditioned multiplicative correction |
| `S[d, t]` | Count scale per codon (predicted from sequence, dataset embedding, and exposure by default; also supports profiled NB2 or observed-mean modes) |
| `alpha[d, t, i]` | NB2 dispersion (fixed or learned); variance is `mu + alpha * mu²` |

The two branches have independent recurrent encoders. The dataset branch uses
sequence, dataset identity, and position; it does not consume `L_bio`.

```text
P[t, d, i]  = (L_bio[t, i] * gamma[d, t, i]) / mean_valid(L_bio * gamma)
mu[t, d, i] = S[d, t] * P[t, d, i]
```

Fixed-reference anchoring enforces a pointwise $\tau$-power conservation gauge
(default $\tau=2$, plus $\tau=1$ arithmetic and $\tau \to 0$ geometric options)
across the configured reference panel with weights $\pi_d$.
The choice of reference panel and weights is part of the model definition.
`log_sigma` in saved exports is the historical name for **log(alpha)**.

![An explicitly simulated example showing two count profiles, their generating shared profile, and dataset corrections. These are not fitted results.](Docs/assets/ribounmix_profiles.svg)

*Illustrative simulation only. Regenerate both README figures with
`python Docs/assets/create_readme_figures.py`.*

**Interpretation matters.** `L_bio` is shared by construction; that does not prove
that it is purely biological. Dataset-specific biology and technical effects can
both enter `gamma`. The bounded transform `rho = L_bio / (1 + L_bio)` is a
diagnostic representation, not a validated physical occupancy measurement.
Because `mu` uses observed target scale, it is not an absolute-abundance
prediction from sequence alone.

## Train with your data

Full experiments require local data assets. This repository does not provide an
automatic download of the complete training collection or a released trained
checkpoint.

- **Multiple datasets:** register profile Parquets in
  `config/dataset_config/` and set `paths.sequences_path`. Profiles include
  `ribo_cds_replicas` with shape `[replicas, codons]`. Dataset IDs must agree with
  the configured encoding and checkpoint reference panel.
- **Benchmarks:** see [benchmark preprocessing](Datasets/benchmarking_data/README.md)
  for the weighted profiles and aligned CDS files.
- **Splits:** multidataset defaults use a common validation panel. Those
  validation predictions are not an independent test set. Benchmark defaults
  use transcript-level train/validation/test partitions.

Inspect the resolved configuration before launching a run; this command does
not train or load the datasets:

```bash
python main_ribounmix_multidataset.py --cfg job --resolve
```

With the required assets available:

```bash
# Joint training on the datasets selected in the configuration.
python main_ribounmix_multidataset.py

# One independent organism benchmark.
python main_ribounmix_benchmarking.py experiment.dataset=human_iwasaki_2014

# Synthetic experiment using its own configuration and dataset mapping.
python main_ribounmix_synthetic.py
```

The full configurations default to GPU execution. For a small CPU debugging run,
set `trainer.accelerator=cpu trainer.devices=1 trainer.precision=32-true
data.num_workers=0`; the data requirements still apply.

Training and prediction write under `checkpoints/`, `logs/`, and `results/`.
Keep the resolved configuration, transcript split, reference panel, and
checkpoint-selection metadata together with each result. Changing these can
change the scientific comparison even when the model class is unchanged.

### Configurations are different experiments

| Setting | Real-data default | Benchmark default | Synthetic default |
|---|---|---|---|
| Decoder shape | Normalized `P = N(L_bio * gamma)` | Normalized `P = N(L_bio * gamma)` | Normalized `P = N(L_bio * gamma)` |
| Gamma reference | Fixed panel (`power_mean`, $\tau=2$) | Fixed panel (singleton fallback) | Fixed panel (`power_mean` / `arithmetic`) |
| NB formulation | Standard NB2 | Mean-gradient reweighted NB2 | Pure NB2 (fixed or learned $\alpha$) |
| Sample reduction | Transcript balanced | Global weighted | Transcript balanced |

The loss combines raw-replica NB2 with raw and NB-VST correlation terms on the
replica consensus; their coefficients and the gamma penalty are configurable.
Use each run's frozen config to describe its objective. One observed profile
stored as one replica does not establish a benefit from biological replication.

## Evaluate and reproduce

Analysis code lives in **`analyses/`**. Training outputs stay in **`results/`**;
derived tables and working figures go in **`analyses/artifacts/`** and **`ICML_draft/`**. See the
[analysis index](analyses/README.md) for experiment-specific commands.

For the synthetic realistic-TASEP quality-score campaigns and ICML paper assets:

```bash
# Dry-run plan check for the coherent continuous-QC main campaign:
python run_ribounmix_tasep_quality.py \
  --design config/experiment_designs/icml_main_balanced_continuous_qc.yaml \
  --output-root /tmp/icml_check --dry-run

# Evaluate a completed campaign and regenerate manuscript tables/figures:
python analyses/analyze_ribounmix_tasep_quality.py \
  --run-root results/ribounmix_realistic_tasep_reformulations_123_nb_only_b32_seed42
python analyses/make_icml_paper_assets.py
```

Use identical held-out transcripts and a common checkpoint rule when comparing
objectives. Transcript-bootstrap intervals are conditional on fitted runs;
show seed variability separately. For transformed-PCC comparisons, use a common
transform such as `log1p`: the saved model-specific NB-VST transform changes
with each model's predicted dispersion.

## Project map

```text
notebooks/                        Interactive model checks and prediction inspection
Models/RiboUnmix/                 Canonical RiboUnmix decoder, shared & bias branches, NB amplitude solver
Models/RiboUnmixLightningModule.py Losses, training steps, cross-replica validation, and prediction export
Dataloaders/RiboUnmix*/           Data loading, masks, replicas, and grouped batches
config/                          Runnable configurations and experiment designs
analyses/                        Analysis and figure-generation source
Tests/                           Scientific and numerical regression checks
Docs/                            Documentation, diagrams, and alignment notes
Datasets/                        Preprocessing source and local data assets
```

Run focused checks from the repository root:

```bash
python -m unittest discover -s Tests -p 'test_ribounmix.py'
python -m unittest discover -s Tests -p 'test_gamma_centering.py'
python -m unittest discover -s Tests -p 'test_stable_training_numerics.py'
```

The project is named **RiboUnmix** (`Models/RiboUnmix/` and
`Models/RiboUnmixLightningModule.py` are the sole canonical model
implementation). Historical experiment directories retain their original names
to preserve provenance; see the [naming migration](Docs/renaming_to_ribounmix.md).

## Research status

This is evolving research code. The repository currently has no license file
or finalized citation metadata. Do not infer performance claims from the toy
figures; use the corresponding experiment reports and frozen configurations.
