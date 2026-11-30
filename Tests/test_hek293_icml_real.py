"""End-to-end tests for the audited 114-dataset HEK293 ICML Real-Data Campaign."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pandas as pd
import yaml

from analyses.build_hek293_114_audited_manifest import build_manifest

ROOT = Path(__file__).resolve().parents[1]


def test_hek293_114_audited_manifest_strict_rules() -> None:
    df, summary = build_manifest()
    official_yaml = yaml.safe_load(
        (ROOT / "config/dataset_config/weighted_hek_riboseq_codon_replicas.yaml").read_text(encoding="utf-8")
    )["dataset_path"]
    assert len(df) == 114
    assert set(df["dataset"]) == set(official_yaml.keys())
    assert "zhu_2025" not in set(df["dataset"])
    assert summary["excluded_extra_qc_rows"] == ["zhu_2025"]

    # Exact preservation of all 40 human-reviewed rows in riboseq_library_kits.tsv
    kits_40 = pd.read_csv(
        ROOT / "analyses/artifacts/real_data/hek293_metadata/riboseq_library_kits.tsv", sep="\t"
    ).set_index("dataset")
    df_idx = df.set_index("dataset")
    for dname, krow in kits_40.iterrows():
        assert df_idx.loc[dname, "riboseq_library_kit"] == krow["riboseq_library_kit"]

    # Critical anti-mistake checks on the 74 audited GSM protocols:
    # 1) santos_2026 GSM8824333 is Sample11 (samples 5-14), NOT NEXTflex (samples 1-4)
    assert df_idx.loc["santos_2026", "riboseq_library_kit"] == "Not reported / unclear"
    # 2) RNA-seq kits must NOT be misassigned as Ribo-seq kits
    for rna_only_ds in ("akichika_2019", "apostolopoulos_2024_Cas13", "chang_2019", "tomuro_2024", "zhou_2024"):
        assert df_idx.loc[rna_only_ds, "riboseq_library_kit"] == "Not reported / unclear"
    # 3) gillen_2021 and wilczynska_2019 (GEO reanalysis pair) MUST share strict_source_cluster
    assert df_idx.loc["gillen_2021", "strict_source_cluster"] == df_idx.loc["wilczynska_2019", "strict_source_cluster"]
    # 4) Multi-year same-lab series MUST share strict_source_cluster
    assert df_idx.loc["ichihara_2021", "strict_source_cluster"] == df_idx.loc["ichihara_2025", "strict_source_cluster"]
    assert df_idx.loc["liu_2025", "strict_source_cluster"] == df_idx.loc["rao_2020", "strict_source_cluster"]
    assert df_idx.loc["weber_2020", "strict_source_cluster"] == df_idx.loc["weber_2024", "strict_source_cluster"]


def test_hek293_icml_real_smoke_prepare_and_lumi_dryrun(tmp_path: Path) -> None:
    out_root = tmp_path / "hek_icml_smoke"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "run_hek293_icml_real.py"),
            "--output-root",
            str(out_root),
            "--prepare",
            "--smoke",
        ],
        cwd=ROOT,
        check=True,
    )
    assign_df = pd.read_csv(out_root / "prepared" / "panel_assignments.csv")
    # Zero cluster or GSE overlap across R1a 4 panels
    r1a = assign_df[assign_df["suite"] == "r1a_four_panel"]
    assert len(r1a) == 114
    assert r1a.groupby("strict_source_cluster")["panel"].nunique().max() == 1
    assert r1a.groupby("gse")["panel"].nunique().max() == 1

    # Zero cluster or GSE overlap across R1b protocol-clash panels
    r1b = assign_df[assign_df["suite"] == "r1b_protocol_clash"]
    assert r1b["panel"].nunique() == 2
    assert r1b.groupby("strict_source_cluster")["panel"].nunique().max() == 1
    assert r1b.groupby("gse")["panel"].nunique().max() == 1

    # Verify LUMI shell scripts syntax and dry-run submission
    subprocess.run(["bash", "-n", str(ROOT / "run_hek293_icml_real_lumi.slurm")], check=True)
    subprocess.run(["bash", "-n", str(ROOT / "submit_hek293_icml_real_lumi.sh")], check=True)
    res = subprocess.run(
        ["bash", str(ROOT / "submit_hek293_icml_real_lumi.sh")],
        cwd=ROOT,
        env={
            "PATH": "/usr/bin:/bin",
            "DRY_RUN": "1",
            "STAGE": "run",
            "OUTPUT_ROOT": str(out_root),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--array=0-3" in res.stdout
