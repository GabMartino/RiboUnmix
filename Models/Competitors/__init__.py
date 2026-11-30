"""External competitor baselines (Tier 1 & Tier 2) for RiboUnmix v2 benchmarking.

Tier 1 (Parametric Statistical Bias & Batch Correction):
  - Choros (Mok et al., 2023): `fit_choros_glm`, `predict_choros_glm_readouts`,
    and two-stage `train_and_predict_choros_to_bigru`
  - Codon-ComBat / NB2-BatchGLM (Zhang et al., 2020 / Lopez et al., 2018 analogue):
    `fit_codon_combat_glm`, `predict_codon_combat_readouts`

Tier 2 (Deep Contextual Sequence & Count-Anchored Models):
  - Riboclette-Cond (Nallapareddy et al., 2025): `RibocletteCondModel`,
    `train_and_predict_riboclette_cond`
  - Riboformer (Shao et al., 2024): `RiboformerTranslator`,
    `train_and_predict_riboformer` (`anchor`, `pool`, `seqonly`)
"""
from Models.Competitors.choros import (
    ChorosFitResult,
    debias_transcript_counts_choros,
    fit_choros_glm,
    predict_choros_glm_readouts,
    train_and_predict_choros_to_bigru,
)
from Models.Competitors.codon_combat import (
    CodonComBatFitResult,
    fit_codon_combat_glm,
    predict_codon_combat_readouts,
)
from Models.Competitors.common import (
    CAMPAIGN_ROOTS,
    CAPTURE_ROOTS,
    CellDatasetBundle,
    SequenceTables,
    compute_profile_metrics,
    evaluate_predictions_dict,
    extract_canonical_footprint_features,
    load_cell_bundle,
    load_evaluation_truth,
    load_sequence_tables,
    panel_definitions,
    prepare_target_cache,
)
from Models.Competitors.riboclette import (
    RibocletteCondModel,
    train_and_predict_riboclette_cond,
)
from Models.Competitors.riboformer import (
    RiboformerTranslator,
    train_and_predict_riboformer,
)

__all__ = [
    "CAMPAIGN_ROOTS",
    "CAPTURE_ROOTS",
    "CellDatasetBundle",
    "ChorosFitResult",
    "CodonComBatFitResult",
    "RibocletteCondModel",
    "RiboformerTranslator",
    "SequenceTables",
    "compute_profile_metrics",
    "debias_transcript_counts_choros",
    "evaluate_predictions_dict",
    "extract_canonical_footprint_features",
    "fit_choros_glm",
    "fit_codon_combat_glm",
    "load_cell_bundle",
    "load_evaluation_truth",
    "load_sequence_tables",
    "panel_definitions",
    "predict_choros_glm_readouts",
    "predict_codon_combat_readouts",
    "prepare_target_cache",
    "train_and_predict_choros_to_bigru",
    "train_and_predict_riboclette_cond",
    "train_and_predict_riboformer",
]
