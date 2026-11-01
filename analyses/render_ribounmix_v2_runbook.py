#!/usr/bin/env python3
"""Render the v2 runbook using the existing offline-math documentation renderer."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bs4 import BeautifulSoup
from analyses.render_ribounmix_model_proposals import render

source = ROOT / "Docs/RiboUnmixv2_model_and_experiments.md"
destination = source.with_suffix(".html")


if __name__ == "__main__":
    render(source, destination, None)
    tree = BeautifulSoup(destination.read_text(), "html.parser")
    tree.select_one(".eyebrow").string = "RiboUnmix v2 · Model and experiment runbook"
    tree.select_one(".hero p").string = (
        "Relative-only formulation revised 10 October 2026 · "
        "Predicted scale, training-only quality scores and matched TASEP experiments"
    )
    destination.write_text(str(tree) + "\n")
