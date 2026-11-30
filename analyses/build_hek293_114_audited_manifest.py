#!/usr/bin/env python3
"""Build the complete, strictly audited 114-dataset HEK293 metadata manifest.

Sources strictly from:
  1. `config/dataset_config/weighted_hek_riboseq_codon_replicas.yaml` (official 114 datasets;
     explicitly rejects the extra 115th `zhu_2025` row present in raw QC rank tables).
  2. `analyses/artifacts/real_data/hek293_metadata/{dataset_metadata.tsv,reviewed_annotations.tsv,
     sample_metadata.tsv,riboseq_library_kits.tsv}` and cached NCBI GEO SOFT records
     `cache/GSE*_self.soft` + `cache/GSE*_gsm.soft`.
  3. `Datasets/data/HEK_riboseq_profile_quality_rank_components.tsv` (filtered 1-to-1 to the 114 datasets).

Enforces:
  - Verbatim preservation of all 40 human-reviewed rows in `riboseq_library_kits.tsv`.
  - Line-by-line audited Ribo-seq library kit, chemistry class, and footprinting nuclease for the
    remaining 74 datasets, NEVER inferring Ribo-seq kits from paired RNA-seq kits, PAR-CLIP kits,
    rRNA depletion kits, or sample ranges not matching the selected GSM (e.g. `santos_2026` Sample11).
  - Strict Lab / GSE / PubMed / GEO-reanalysis connected-component clustering (`strict_source_cluster`),
    keeping shared GSEs, shared PubMed IDs, shared GEO submitters/last contributors, and the
    `{gillen_2021, wilczynska_2019}` reanalysis pair atomic across all disjoint panel splits.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyses.fetch_hek293_ncbi_metadata import joined, parse_soft
from Utils.real_panel_convergence import infer_source_identifier
META_DIR = ROOT / "analyses/artifacts/real_data/hek293_metadata"
DATASET_YAML = ROOT / "config/dataset_config/weighted_hek_riboseq_codon_replicas.tsv"
OFFICIAL_YAML = ROOT / "config/dataset_config/weighted_hek_riboseq_codon_replicas.yaml"
QC_COMP_TSV = ROOT / "Datasets/data/HEK_riboseq_profile_quality_rank_components.tsv"
OUT_TSV = META_DIR / "hek293_114_audited_manifest.tsv"
OUT_JSON = META_DIR / "hek293_114_audit_summary.json"

UNKNOWN_KIT = "Not reported / unclear"

# Line-by-line audited annotations for the 74 datasets not in `riboseq_library_kits.tsv`
# (and chemistry/nuclease refinements for the 40 already in `riboseq_library_kits.tsv`).
# Format: dataset -> (riboseq_library_kit, chemistry_class, nuclease, kit_audit_note)
AUDITED_74_PROTOCOLS: dict[str, tuple[str, str, str, str]] = {
    "akichika_2019": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "Ribo-seq uses preadenylated linker ligation and cDNA circularization; TruSeq is explicitly for mRNA-seq.",
    ),
    "andreev_2015_rep1": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "Cites Ingolia et al. (2012) Nature Protocols; Oligotex is for mRNA isolation.",
    ),
    "andreev_2015_rep2": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "Cites Ingolia et al. (2012) Nature Protocols; same GSE55195 series as andreev_2015_rep1 on HiSeq 2000.",
    ),
    "apostolopoulos_2024_Cas13": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "Ribo-seq uses preadenylated linker ligation and cDNA circularization; TruSeq Stranded Total RNA Gold is for RNA-seq.",
    ),
    "apostolopoulos_2024_dCas13": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "Ribo-seq uses preadenylated linker ligation and cDNA circularization; TruSeq Stranded Total RNA Gold is for RNA-seq.",
    ),
    "chang_2019": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "Ribo-seq cites Ingolia (2012) with Calviello (2016) modifications; TruSeq RNA Sample Prep is for RNA-seq.",
    ),
    "cipullo_2023": (
        "TruSeq Small RNA",
        "Dual adapter ligation (TruSeq Small RNA)",
        "RNase I",
        "Explicitly states RPF RNA libraries were generated using TruSeq Small RNA Library Prep Kit (Illumina) with minor modifications.",
    ),
    "cui_2024": (
        "NEBNext Small RNA",
        "Dual adapter ligation (NEBNext Small RNA)",
        "RNase I / TruSeq Nuclease",
        "RPFs isolated via TruSeq Ribo Profile pipeline; cDNA libraries explicitly constructed with NEBNext Small RNA Library Prep Set.",
    ),
    "dong_2025": (
        "GenSeq Ribo Profile",
        "Linker ligation + circularization",
        "Not specified",
        "Explicitly states ribosome profiling followed GenSeq Ribo Profile Kit (3' adapter ligation, RT, circularization).",
    ),
    "eichhorn_2014": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "Constructed as described in Subtelny et al. (2014) GSE52809; no commercial Ribo-seq library kit named.",
    ),
    "han_2020": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "RNase I footprinting, preadenylated linker ligation, and cDNA circularization without a named commercial kit.",
    ),
    "han_2021": (
        UNKNOWN_KIT,
        "Poly(A) tailing + circularization",
        "RNase I",
        "E. coli poly(A) polymerase tailing, barcoded oligo(dT)VN RT, and CircLigase II circularization; no commercial kit.",
    ),
    "havkin-solomon_2023": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "Adapted from Ingolia et al. (2012) Nature Protocols without a named commercial kit.",
    ),
    "hia_2019": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "Ribo-seq uses preadenylated linker ligation and cDNA circularization; TruSeq is explicitly for mRNA-seq.",
    ),
    "huang_2026": (
        UNKNOWN_KIT,
        "Dual adapter ligation",
        "RNase I",
        "RNase I digestion, 5' and 3' adapter ligation, RT-PCR citing Ingolia et al. (2012); no commercial kit named.",
    ),
    "ichihara_2025": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "Ribo-seq uses NI-810..817 barcoded DNA linker ligation and CircLigase II; NEBNext Ultra and Lexogen QuantSeq are for RNA-seq.",
    ),
    "ichihara_2025_si": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "Ribo-seq uses NI-810..817 barcoded DNA linker ligation and CircLigase II; NEBNext Ultra and Lexogen QuantSeq are for RNA-seq.",
    ),
    "ingolia_2012": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "Original Ingolia preadenylated linker ligation and cDNA circularization across low/medium/high footprinting conditions.",
    ),
    "jia_2025": (
        UNKNOWN_KIT,
        "Poly(A) tailing + Ezra 5' ligation",
        "Not specified",
        "Custom Ezra enzyme + E. coli Poly(A) Polymerase + 5' adapter ligation on streptavidin beads; no commercial Ribo-seq kit.",
    ),
    "kashiwagi_2021": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "Ribo-seq uses preadenylated linker ligation and cDNA circularization; TruSeq Stranded mRNA is for RNA-seq.",
    ),
    "klauer_2025": (
        "NEBNext Small RNA",
        "Dual adapter ligation (NEBNext Small RNA)",
        "Not specified",
        "Explicitly states Ribo-seq samples were prepared with NEBNext Multiplex Small RNA Library Prep Kit (NEBNext Ultra II is for RNA-seq).",
    ),
    "koubek_2025": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "Not specified",
        "240 ng input protocol citing Ingolia et al. (2009) and accompanying manuscript; no commercial kit named.",
    ),
    "landthaler_2020": (
        "NEBNext Ultra Directional",
        "Adapter ligation (NEBNext Ultra Directional)",
        "Not specified",
        "Explicitly states Ribo-seq library was generated using NEB Ultra Directional library preparation kit.",
    ),
    "li_2022_1kcells": (
        UNKNOWN_KIT,
        "Poly(A) + template-switching",
        "RNase I",
        "Low-input RNase footprinting (1,000 cells): E. coli poly(A) tailing + modified SMART-RT customized template-switching oligos.",
    ),
    "li_2022_50kcells": (
        UNKNOWN_KIT,
        "Poly(A) + template-switching",
        "RNase I",
        "Low-input RNase footprinting (50,000 cells): E. coli poly(A) tailing + modified SMART-RT customized template-switching oligos.",
    ),
    "li_2022_high": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I (high dose)",
        "500 U RNase I high-dose footprinting; GSM states medium/high dose conditions used McGlincy & Ingolia (2017) adapter ligation.",
    ),
    "li_2022_std": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "Conventional Ribo-seq comparator prepared via McGlincy & Ingolia (2017) adapter ligation.",
    ),
    "liu_2019": (
        "TruSeq Ribo Profile",
        "TruSeq / ARTseq Ribo Profile",
        "TruSeq Nuclease / RNase I",
        "Explicitly states ribosome footprint libraries were constructed using Illumina TruSeq Ribo Profiling (Mammalian) Kit.",
    ),
    "liu_2025": (
        "D-Plex Small RNA",
        "Poly(A) + template-switching (D-Plex)",
        "RNase I",
        "Explicitly states RPF libraries were generated using Diagenode D-Plex Small RNA Kit (NEBNext Ultra II is for RNA-seq).",
    ),
    "m6atrans_2025": (
        UNKNOWN_KIT,
        "Linker ligation + circularization (5N UMI)",
        "RNase I",
        "McGlincy (2017) workflow with CircLigase II and custom 5N UMI adapter; NEBNext index primers and RiboMinus depletion.",
    ),
    "mao_2019": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "RNase I digestion, T4 Rnl2 truncated 3' linker ligation, RT, and CircLigase II circularization; no commercial kit.",
    ),
    "mao_2019_aaa": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "Second sh-Scram control replicate from GSE129194; same T4 Rnl2 + CircLigase II workflow as mao_2019.",
    ),
    "mao_2023_chx": (
        UNKNOWN_KIT,
        "Poly(A) tailing + Ezra 5' ligation",
        "RNase I",
        "Ezra-seq workflow (PAP1 polyadenylation + T4 Rnl2 5' adapter ligation) without a commercial library kit.",
    ),
    "martinez_2019": (
        "TruSeq Ribo Profile",
        "TruSeq / ARTseq Ribo Profile",
        "RNase I / TruSeq Nuclease",
        "Explicitly states Ribo-seq libraries were prepared utilizing Illumina TruSeq Ribo Profile kit.",
    ),
    "matsuura_suzuki_2022": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "RNase I footprinting, preadenylated linker ligation, and cDNA circularization without a named commercial kit.",
    ),
    "mazor_2018": (
        UNKNOWN_KIT,
        "Poly(A) tailing + barcoded RT",
        "RNase I",
        "RNase I digestion followed by poly(A) tailing and barcoded oligo RT; no commercial kit named.",
    ),
    "mazor_2018_chx": (
        UNKNOWN_KIT,
        "Poly(A) tailing + barcoded RT",
        "RNase I",
        "CHX-pretreated control from GSE112643; same RNase I + poly(A) tailing workflow as mazor_2018.",
    ),
    "muller_2023": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "RNase I footprinting and library preparation citing McGlincy & Ingolia (2017); no commercial kit named.",
    ),
    "oh_2016": (
        "TruSeq Ribo Profile",
        "TruSeq / ARTseq Ribo Profile",
        "RNase I",
        "Explicitly cites Epicentre ARTseq Ribosome Profiling Kit (the commercial predecessor renamed Illumina TruSeq Ribo Profile).",
    ),
    "philippe_2020": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "RNase I footprinting, adapter ligation, RT, and cDNA circularization; NEBNext Ultra II is only for sgLARP1 RNA-seq.",
    ),
    "pkm_2022": (
        "D-Plex Small RNA",
        "Poly(A) + template-switching (D-Plex)",
        "RNase I",
        "Explicitly states size-selected RPFs were processed with Diagenode D-Plex Small RNA-Seq Kit (CATS RNA-seq v2 is for RNA-seq).",
    ),
    "rao_2025": (
        "D-Plex Small RNA",
        "Poly(A) + template-switching (D-Plex)",
        "Not specified",
        "Explicitly states ribosome profiling libraries were prepared using Diagenode D-Plex Small RNA-Seq Kit (NEBNext Ultra II is for RNA-seq).",
    ),
    "remes_2022": (
        UNKNOWN_KIT,
        "Dual adapter ligation",
        "RNase I",
        "RNase 1 digestion, preadenylated 3' adapter (T4 Rnl2) + 5' RNA adapter (T4 Rnl1) + DSN depletion; note GSM describes mitoribosome gradient.",
    ),
    "rozman_2025_spike": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "RNase I footprinting and NebNext rRNA Depletion v2; NEBNext Ultra II directional kit is explicitly for RNA-seq.",
    ),
    "saito_2024_15": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "RNase I footprinting, preadenylated linker ligation, and cDNA circularization without a named commercial kit.",
    ),
    "santos_2026": (
        UNKNOWN_KIT,
        "Not reported / unclear",
        "Not specified",
        "Selected GSM8824333 is Sample11; protocol states samples 5-14 used Gunnigmann et al. (2023) while NEXTflex v3 was only samples 1-4.",
    ),
    "sauer_2019": (
        UNKNOWN_KIT,
        "Dual adapter ligation",
        "RNase",
        "Preadenylated barcoded 3' adapter ligation followed by 5' adapter ligation and RT-PCR; no commercial kit named.",
    ),
    "schneider_poetsch_2024": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "Ribo-seq uses preadenylated linker ligation and cDNA circularization; Illumina Stranded/TruSeq Gold are for RNA-seq.",
    ),
    "sehrawat_2022": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "RNase I footprinting and library construction citing Ingolia et al. (2012); no commercial kit named.",
    ),
    "sharma_2020_dmso": (
        UNKNOWN_KIT,
        "Linker ligation + circularization (6N UMI)",
        "RNase I",
        "RNase I digest, 6N barcoded 3' linker ligation, Ribo-Zero Gold depletion, and cDNA circularization; no commercial library kit.",
    ),
    "sharma_2021_100ug_2minchx": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "Same GSE136940 adapter ligation, RT, and circularization workflow as sharma_2021 without a named commercial kit.",
    ),
    "sharma_2021_100ug_5minchx": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "Same GSE136940 adapter ligation, RT, and circularization workflow as sharma_2021 without a named commercial kit.",
    ),
    "sharma_2021_200_1minugchx": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "Same GSE136940 adapter ligation, RT, and circularization workflow as sharma_2021 without a named commercial kit.",
    ),
    "sharma_2021_200_2minugchx": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "Same GSE136940 adapter ligation, RT, and circularization workflow as sharma_2021 without a named commercial kit.",
    ),
    "sharma_2021_300U": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I (300 U)",
        "Same GSE136940 adapter ligation, RT, and circularization workflow as sharma_2021 (300 U RNase I).",
    ),
    "sharma_2021_500U": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I (500 U)",
        "Same GSE136940 adapter ligation, RT, and circularization workflow as sharma_2021 (500 U RNase I).",
    ),
    "sharma_2021_700U": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I (700 U)",
        "Same GSE136940 adapter ligation, RT, and circularization workflow as sharma_2021 (700 U RNase I).",
    ),
    "sidrauski_2015": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "RNase I footprinting, preadenylated linker ligation, and cDNA circularization without a named commercial kit.",
    ),
    "song_2019": (
        UNKNOWN_KIT,
        "Not reported / unclear",
        "RNase",
        "WT_RNase_Riboseq branch of GSE124558; shared GSM text only lists RNA-seq and PAR-CLIP kits, omitting Ribo-seq kit.",
    ),
    "song_2019_MNase": (
        UNKNOWN_KIT,
        "Not reported / unclear",
        "MNase",
        "WT_MNase_Riboseq branch of GSE124558; MNase nuclease explicit in GSM title, Ribo-seq library kit omitted in GSM text.",
    ),
    "soto_2021": (
        UNKNOWN_KIT,
        "Linker ligation + circularization (4N+10N UMI)",
        "RNase I",
        "Modified Ingolia (2012) workflow with randomized 5' 4N and 3' 10N UMI linkers; no commercial kit named.",
    ),
    "tang_2017": (
        UNKNOWN_KIT,
        "Poly(A) tailing + circularization",
        "RNase I",
        "RNase I digestion, poly(A) tailing, cDNA circularization, and relinearization without a named commercial kit.",
    ),
    "tebaldi_2018": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "Standard RIBO-seq comparator branch (RNase I, 3' adapter ligation, RT, cDNA circularization); no commercial kit named.",
    ),
    "thalalla_2025": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "Not specified",
        "3' adapter ligation, RT, and cDNA circularization without a named commercial kit.",
    ),
    "tomuro_2024": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "HEK293 Ribo-seq uses RNase I, preadenylated linker ligation, and circularization (MNase is for E. coli; TruSeq/SMARTer are for RNA-seq).",
    ),
    "tomuro_2024_dmso": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "HEK293 DMSO Ribo-seq uses RNase I, preadenylated linker ligation, and circularization (TruSeq/SMARTer are for RNA-seq).",
    ),
    "tomuro_2024_hs": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "HEK293 HS_CT untreated control Ribo-seq uses RNase I, preadenylated linker ligation, and circularization.",
    ),
    "vaninsberghe_2021": (
        UNKNOWN_KIT,
        "Dual adapter ligation (scRibo-seq)",
        "MNase",
        "FACS single-cell Ribo-seq digested with Micrococcal Nuclease (MNase) and one-pot T4 Rnl2 + T4 Rnl1 dual ligation.",
    ),
    "wan_2016": (
        UNKNOWN_KIT,
        "Poly(A) tailing + circularization",
        "RNase I",
        "RNase I digestion, poly(A) tailing, cDNA circularization, and relinearization without a named commercial kit.",
    ),
    "wei_2022": (
        "TruSeq Small RNA",
        "Dual adapter ligation (TruSeq Small RNA)",
        "RNase I",
        "Explicitly states RPF library was prepared as described in the Illumina Small RNA Library Prep Reference Guide.",
    ),
    "zhou_2024": (
        UNKNOWN_KIT,
        "Dual linker ligation (Buchbender/McGlincy)",
        "RNase I",
        "Modified McGlincy & Buchbender RPF 3'-linker + cDNA 3'-linker ligation; TruSeq Strand-Specific mRNA is for RNA-seq.",
    ),
    "zhu_2024": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "RNase I",
        "Input monosome footprints citing Ingolia (2012) and McGlincy & Ingolia (2017); no commercial kit named.",
    ),
    "zhu_2025_chx": (
        UNKNOWN_KIT,
        "Linker ligation + circularization",
        "Not specified",
        "Cites Zhu et al. (2022) linker-ligation Ribo-seq with Galen riboPOOL rRNA depletion; no commercial library kit named.",
    ),
    "zou_2022": (
        "D-Plex Small RNA",
        "Poly(A) + template-switching (D-Plex)",
        "RNase I",
        "Ribo-lite HEK293_1000_Ribo explicitly prepared with Diagenode CATS small RNA-seq kit (commercial predecessor of D-Plex).",
    ),
}

# Chemistry and nuclease refinements for the 40 already-reviewed datasets in `riboseq_library_kits.tsv`
REVIEWED_40_CHEM_NUCLEASE: dict[str, tuple[str, str]] = {
    "patel_2020": ("TruSeq / ARTseq Ribo Profile", "TruSeq Nuclease / RNase I"),
    "calviello_2016": ("Dual adapter ligation", "RNase I"),
    "gillen_2021": ("NEXTflex 4N adapter", "RNase I"),
    "oconnell_2025_centri": ("Poly(A) + template-switching (SMARTer)", "RNase I"),
    "sako_2020": ("TruSeq / ARTseq Ribo Profile", "RNase I"),
    "woo_2018": ("Linker ligation + circularization", "RNase I"),
    "weber_2024": ("Linker ligation + circularization", "RNase I"),
    "oconnell_2025_triton_01": ("Poly(A) + template-switching (SMARTer)", "RNase I"),
    "zhang_2018_hek": ("Linker ligation + circularization", "RNase I"),
    "oconnell_2025_triton_05": ("Poly(A) + template-switching (SMARTer)", "RNase I"),
    "oconnell_2025_nocentri": ("Poly(A) + template-switching (SMARTer)", "RNase I"),
    "volegova_2018": ("Linker ligation + circularization", "RNase I"),
    "weber_2020": ("Linker ligation + circularization", "RNase I"),
    "oconnell_2025_triton_1": ("Poly(A) + template-switching (SMARTer)", "RNase I"),
    "rozman_2025": ("Linker ligation + circularization", "RNase I"),
    "weber_2022": ("Linker ligation + circularization", "RNase I"),
    "sharma_2021": ("Linker ligation + circularization", "RNase I"),
    "riepe_2018": ("Linker ligation + circularization", "RNase I"),
    "iwasaki_2018": ("Linker ligation + circularization", "RNase I"),
    "lee_2025": ("IVT + linker workflow", "RNase I"),
    "lyabin_2020": ("TruSeq / ARTseq Ribo Profile", "RNase I"),
    "shichino_2024": ("Linker ligation + circularization", "RNase I"),
    "iwasaki_2014": ("Linker ligation + circularization", "RNase I"),
    "wu_2021": ("Linker ligation + circularization", "RNase I"),
    "spijker_2022_rnase": ("Linker ligation + circularization", "RNase I"),
    "yoon_2025": ("Linker ligation + circularization", "RNase I"),
    "wilczynska_2019": ("NEXTflex 4N adapter", "RNase I"),
    "wu_2020_hek": ("TruSeq / ARTseq Ribo Profile", "TruSeq Nuclease / RNase I"),
    "ichihara_2021": ("Linker ligation + circularization", "RNase I"),
    "spijker_2022_rnase_at": ("Linker ligation + circularization", "RNase A+T"),
    "kito_2023": ("Linker ligation + circularization", "RNase I"),
    "barrington_2023": ("QIAseq miRNA (3' UMI)", "RNase I"),
    "eliseeva_2024": ("Linker ligation + circularization (UMI)", "RNase I"),
    "ichihara_2021_chx": ("Linker ligation + circularization", "RNase I"),
    "ichihara_2021_si": ("Linker ligation + circularization", "RNase I"),
    "rao_2020": ("Poly(A) + template-switching (D-Plex)", "RNase I"),
    "mao_2023": ("Poly(A) tailing + Ezra 5' ligation", "RNase I"),
    "sharma_2021_900U": ("Linker ligation + circularization", "RNase I (900 U)"),
    "suzuki_2020": ("Linker ligation + circularization", "RNase I"),
    "weber_2020_ctr": ("Linker ligation + circularization", "RNase I"),
}


def platform_label(value: Any) -> str:
    if pd.isna(value) or not str(value).strip():
        return UNKNOWN_KIT
    names = {item.strip().removeprefix("Illumina ") for item in str(value).split("|") if item.strip()}
    if len(names) > 1:
        return "Mixed platforms"
    return next(iter(names), UNKNOWN_KIT)


def build_manifest() -> tuple[pd.DataFrame, dict[str, Any]]:
    official_map = yaml.safe_load(OFFICIAL_YAML.read_text(encoding="utf-8"))["dataset_path"]
    official_114 = sorted(official_map.keys())
    if len(official_114) != 114:
        raise ValueError(f"Expected 114 official datasets, got {len(official_114)}")
    if "zhu_2025" in official_114:
        raise ValueError("zhu_2025 must NOT be in the 114-dataset HEK293 cohort")

    ds_meta = pd.read_csv(META_DIR / "dataset_metadata.tsv", sep="\t")
    rev_meta = pd.read_csv(META_DIR / "reviewed_annotations.tsv", sep="\t")
    kits_40 = pd.read_csv(META_DIR / "riboseq_library_kits.tsv", sep="\t")
    qc_raw = pd.read_csv(QC_COMP_TSV, sep="\t")

    if set(ds_meta["dataset"]) != set(official_114):
        raise ValueError("dataset_metadata.tsv does not match the 114 official datasets")
    if set(rev_meta["dataset"]) != set(official_114):
        raise ValueError("reviewed_annotations.tsv does not match the 114 official datasets")

    extra_in_qc = sorted(set(qc_raw["dataset"]) - set(official_114))
    qc_114 = qc_raw[qc_raw["dataset"].isin(official_114)].copy()
    if len(qc_114) != 114 or qc_114["dataset"].duplicated().any():
        raise ValueError("QC table after filtering to official 114 datasets does not have 114 unique rows")

    kits_40_map = kits_40.set_index("dataset").to_dict(orient="index")
    if set(kits_40_map.keys()) | set(AUDITED_74_PROTOCOLS.keys()) != set(official_114):
        missing = set(official_114) - (set(kits_40_map.keys()) | set(AUDITED_74_PROTOCOLS.keys()))
        extra = (set(kits_40_map.keys()) | set(AUDITED_74_PROTOCOLS.keys())) - set(official_114)
        raise ValueError(f"Protocol audit coverage mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    if set(kits_40_map.keys()) & set(AUDITED_74_PROTOCOLS.keys()):
        raise ValueError("Overlap between kits_40 and AUDITED_74_PROTOCOLS")
    if set(REVIEWED_40_CHEM_NUCLEASE.keys()) != set(kits_40_map.keys()):
        raise ValueError("REVIEWED_40_CHEM_NUCLEASE keys must match riboseq_library_kits.tsv")

    cache = META_DIR / "cache"
    geo_contacts: dict[str, dict[str, str]] = {}
    for gse in sorted(ds_meta["gse"].unique()):
        soft_path = cache / f"{gse}_self.soft"
        srec = parse_soft(soft_path.read_text(encoding="utf-8-sig")).get(gse, {})
        contrib = joined(srec, "Series_contributor")
        last_contrib = contrib.split("|")[-1].strip() if contrib else ""
        geo_contacts[gse] = {
            "contact_name": joined(srec, "Series_contact_name").strip(),
            "contact_email": joined(srec, "Series_contact_email").strip(),
            "contact_institute": joined(srec, "Series_contact_institute").strip(),
            "last_contributor": last_contrib,
        }

    # Build strict Lab / GSE / PubMed / Reanalysis connected components
    parent = {d: d for d in official_114}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    by_gse: dict[str, list[str]] = defaultdict(list)
    by_pmid: dict[str, list[str]] = defaultdict(list)
    by_contact: dict[str, list[str]] = defaultdict(list)
    by_email: dict[str, list[str]] = defaultdict(list)
    by_last_contrib: dict[str, list[str]] = defaultdict(list)
    by_ay: dict[str, list[str]] = defaultdict(list)

    for _, r in ds_meta.iterrows():
        d = str(r["dataset"])
        gse = str(r["gse"])
        by_gse[gse].append(d)
        by_ay[infer_source_identifier(d)].append(d)
        for p in str(r["pubmed_ids"]).split("|"):
            p_clean = p.strip()
            if p_clean and p_clean.lower() != "nan":
                by_pmid[p_clean].append(d)
        gc = geo_contacts[gse]
        if gc["contact_name"]:
            by_contact[gc["contact_name"].lower()].append(d)
        if gc["contact_email"]:
            by_email[gc["contact_email"].lower()].append(d)
        if gc["last_contributor"]:
            # Normalize e.g. "Iwasaki,,Shintaro" and "Shintaro,,Iwasaki"
            tokens = tuple(sorted(t.strip().lower() for t in gc["last_contributor"].split(",") if t.strip()))
            if len(tokens) >= 2:
                by_last_contrib[" ".join(tokens)].append(d)

    for group_map in (by_gse, by_pmid, by_contact, by_email, by_last_contrib, by_ay):
        for _, dlist in group_map.items():
            for d in dlist[1:]:
                union(dlist[0], d)

    # Explicit GEO reanalysis & lab links verified in GSM4793181 and GSE55195/GSE274847
    union("gillen_2021", "wilczynska_2019")
    union("andreev_2015_rep1", "oconnell_2025_centri")

    cluster_members: dict[str, list[str]] = defaultdict(list)
    for d in official_114:
        cluster_members[find(d)].append(d)
    cluster_id_map: dict[str, str] = {}
    for root_name, members in sorted(cluster_members.items()):
        cid = f"cluster_{members[0]}"
        for m in members:
            cluster_id_map[m] = cid

    rev_idx = rev_meta.set_index("dataset")
    qc_idx = qc_114.set_index("dataset")
    qc_cols = [c for c in qc_114.columns if c != "dataset"]

    rows: list[dict[str, Any]] = []
    for _, r in ds_meta.sort_values("dataset").iterrows():
        d = str(r["dataset"])
        gse = str(r["gse"])
        gc = geo_contacts[gse]
        if d in kits_40_map:
            kit = str(kits_40_map[d]["riboseq_library_kit"])
            kit_note = str(kits_40_map[d]["note"])
            chem, nuc = REVIEWED_40_CHEM_NUCLEASE[d]
            kit_src = "reviewed_40_table"
        else:
            kit, chem, nuc, kit_note = AUDITED_74_PROTOCOLS[d]
            kit_src = "gsm_soft_audit_74"

        reanalysis_peer = (
            "wilczynska_2019"
            if d == "gillen_2021"
            else ("gillen_2021" if d == "wilczynska_2019" else "")
        )
        entry: dict[str, Any] = {
            "dataset": d,
            "parquet_rel_path": str(official_map[d]).lstrip("./"),
            "gse": gse,
            "gsms": str(r["gsms"]),
            "biosamples": str(r["biosamples"]),
            "biosample_count": int(r["listed_biosamples"]),
            "pubmed_ids": "" if pd.isna(r["pubmed_ids"]) else str(r["pubmed_ids"]),
            "author_year_source": infer_source_identifier(d),
            "strict_source_cluster": cluster_id_map[d],
            "strict_cluster_size": len(cluster_members[find(d)]),
            "reanalysis_linked_dataset": reanalysis_peer,
            "contact_name": gc["contact_name"],
            "contact_institute": gc["contact_institute"],
            "last_contributor": gc["last_contributor"],
            "sequencing_platform": platform_label(r["instruments"]),
            "raw_instruments": "" if pd.isna(r["instruments"]) else str(r["instruments"]),
            "cell_lines": "" if pd.isna(r["cell_lines"]) else str(r["cell_lines"]),
            "riboseq_library_kit": kit,
            "chemistry_class": chem,
            "nuclease": nuc,
            "kit_annotation_source": kit_src,
            "kit_audit_note": kit_note,
            "selected_condition": "" if pd.isna(rev_idx.loc[d, "selected_condition"]) else str(rev_idx.loc[d, "selected_condition"]),
            "review_note": "" if pd.isna(rev_idx.loc[d, "review_note"]) else str(rev_idx.loc[d, "review_note"]),
        }
        for col in qc_cols:
            val = qc_idx.loc[d, col]
            entry[col] = int(val) if col in {"quality_rank", "rank_component_count"} or col.startswith("rank_") else float(val)
        rows.append(entry)

    df = pd.DataFrame(rows)
    summary = {
        "dataset_count": len(df),
        "excluded_extra_qc_rows": extra_in_qc,
        "unique_gse_count": int(df["gse"].nunique()),
        "strict_source_cluster_count": int(df["strict_source_cluster"].nunique()),
        "max_strict_cluster_size": int(df["strict_cluster_size"].max()),
        "kit_counts": dict(Counter(df["riboseq_library_kit"]).most_common()),
        "chemistry_counts": dict(Counter(df["chemistry_class"]).most_common()),
        "nuclease_counts": dict(Counter(df["nuclease"]).most_common()),
        "platform_counts": dict(Counter(df["sequencing_platform"]).most_common()),
        "reanalysis_links_enforced": [["gillen_2021", "wilczynska_2019"]],
        "multi_study_clusters": {
            cid: sorted(grp["dataset"].tolist())
            for cid, grp in df.groupby("strict_source_cluster")
            if len(grp) > 1
        },
        "source_sha256": {
            "weighted_hek_yaml": hashlib.sha256(OFFICIAL_YAML.read_bytes()).hexdigest(),
            "dataset_metadata_tsv": hashlib.sha256((META_DIR / "dataset_metadata.tsv").read_bytes()).hexdigest(),
            "reviewed_annotations_tsv": hashlib.sha256((META_DIR / "reviewed_annotations.tsv").read_bytes()).hexdigest(),
            "riboseq_library_kits_tsv": hashlib.sha256((META_DIR / "riboseq_library_kits.tsv").read_bytes()).hexdigest(),
            "qc_components_tsv": hashlib.sha256(QC_COMP_TSV.read_bytes()).hexdigest(),
        },
    }
    return df, summary


def main() -> None:
    df, summary = build_manifest()
    df.to_csv(OUT_TSV, sep="\t", index=False)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_TSV} ({len(df)} datasets, {summary['strict_source_cluster_count']} strict lab/study clusters).")
    print("Kit counts:", summary["kit_counts"])
    print("Chemistry counts:", summary["chemistry_counts"])


if __name__ == "__main__":
    main()
