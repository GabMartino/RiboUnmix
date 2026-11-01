#!/usr/bin/env python3
"""Render the TASEP/capture manual with offline equations and accessible MathML."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bs4 import BeautifulSoup
from analyses.render_ribounmix_model_proposals import render


if __name__ == "__main__":
    source = ROOT / "Docs/TODO/RiboUnmix_synthetic_tasep_capture_data_manual.md"
    destination = source.with_suffix(".html")
    render(source, destination, None)
    document = BeautifulSoup(destination.read_text(), "html.parser")
    document.select_one(".eyebrow").string = "Synthetic TASEP capture · Data-generation manual"
    document.select_one(".hero p").string = "Updated 10 October 2026 · Standard mean-one q · No normalization after capture"
    destination.write_text(str(document) + "\n", encoding="utf-8")
