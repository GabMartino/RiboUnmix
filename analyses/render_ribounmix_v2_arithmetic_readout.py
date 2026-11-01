#!/usr/bin/env python3
"""Build a documentation-only, offline HTML report from authenticated summaries.

No training, source-count processing, prediction regeneration, or experiment
aggregation occurs. Only the new report and its dedicated QA assets are written.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

import bs4
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyses.render_ribounmix_model_proposals import (
    MATH_PATTERN, MATHJAX_SHA256, MATHJAX_URL, STYLE, validate,
)

SOURCE = ROOT / "analyses/templates/ribounmix_v2_arithmetic_readout.html"
OUTPUT = ROOT / "Docs/RiboUnmixv2_arithmetic_readout_and_validation.html"
QA = ROOT / "Docs/assets/ribounmix_v2_arithmetic_readout_20261013"
OLD = ROOT / "analyses/artifacts/synthetic/ribounmix_v2_offline_diagnostics_20261012"
OFFLINE = ROOT / "analyses/artifacts/synthetic/ribounmix_v2_cds_feasibility_20261013/offline"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def one(records: list[dict[str, str]], **key: str) -> dict[str, str]:
    found = [r for r in records if all(r.get(k) == v for k, v in key.items())]
    if len(found) != 1:
        raise ValueError(f"Expected exactly one evidence row: {key}; found {len(found)}")
    return found[0]


def table(caption: str, headers: list[str], body: list[list[str]], name: str) -> str:
    head = "".join(f'<th scope="col">{html.escape(x)}</th>' for x in headers)
    rendered = "".join("<tr>" + "".join(f"<td>{html.escape(x)}</td>" for x in r) + "</tr>" for r in body)
    return (f'<div class="table-scroll"><table class="numeric" id="{name}">'
            f"<caption>{html.escape(caption)}</caption><thead><tr>{head}</tr></thead>"
            f"<tbody>{rendered}</tbody></table></div>")


def authenticated_tables() -> tuple[dict[str, str], list[Path]]:
    """Require the exact saved numerical artifacts, not freshly recomputed metrics."""
    manifests = [OLD / "provenance_manifest.json", OFFLINE / "provenance.json"]
    paths = [OLD / "recovery_summary.csv", OLD / "paired_recovery_differences.csv",
             OLD / "report.md", OLD / "verification.json",
             OFFLINE / "sensitivity_summary.csv", OFFLINE / "sensitivity_invariants.json"]
    known = {}
    for path in manifests:
        for entry in json.loads(path.read_text())["outputs"]:
            known[entry["path"]] = entry["sha256"]
    for path in paths:
        if sha(path) != known.get(str(path.relative_to(ROOT))):
            raise ValueError(f"Saved evidence hash mismatch: {path}")
    recovery, paired, sensitivity = rows(paths[0]), rows(paths[1]), rows(paths[4])
    definitions = [
        ("Observed-count pooling, score weights", "observed", "pooling", "score", "A_raw"),
        ("Gamma = 1 model: L", "fitted", "predicted_unity", "native", "L"),
        ("Learned gamma, equal reference: L", "fitted", "predicted_gamma_equal", "native", "L"),
        ("Learned gamma, equal reference: arithmetic R", "fitted", "predicted_gamma_equal", "native", "A_raw"),
        ("Learned gamma, score reference: L", "fitted", "predicted_gamma_score", "native", "L"),
        ("Learned gamma, score reference: arithmetic R", "fitted", "predicted_gamma_score", "native", "A_raw"),
    ]
    recovery_body = []
    for label, source, arm, weighting, readout in definitions:
        values = []
        for metric in ("pcc", "spearman", "rmse"):
            row = one(recovery, panel="all_sixteen", source=source, arm=arm,
                      weighting=weighting, readout=readout, target="K", metric=metric)
            assert (int(row["n_total"]), int(row["n_valid"]), int(row["n_undefined"])) == (1920, 1920, 0)
            values.append(f'{float(row["median"]):.5f}')
        recovery_body.append([label, *values])
    paired_body, sensitivity_body = [], []
    for arm, label, weights in (("predicted_gamma_equal", "Equal reference", "uniform"),
                                ("predicted_gamma_score", "Score reference", "score")):
        for metric, title in (("pcc", "Pearson"), ("spearman", "Spearman"), ("rmse", "Shape RMSE")):
            row = one(paired, panel="all_sixteen", source="fitted", arm=arm, weighting="native",
                      readout="A_raw", target="K", baseline="matched_unity", metric=metric)
            assert (int(row["n_paired"]), int(row["n_undefined_pairs"])) == (1920, 0)
            paired_body.append([label, title, f'{float(row["median_paired_difference"]):+.6f}',
                                f'[{float(row["ci_low"]):+.6f}, {float(row["ci_high"]):+.6f}]'])
        for intervention, factor, title in (("scale", "0.1", "One profile × 0.1"),
                                           ("scale", "10.0", "One profile × 10"),
                                           ("duplicate", "2.0", "Duplicate with extra weight"),
                                           ("leave_one_out", "0.0", "Leave one dataset out")):
            vals = []
            for metric in ("output_change_rmse", "delta_K_pcc"):
                row = one(sensitivity, arm=arm, weights=weights, intervention=intervention,
                          factor=factor, readout="A_raw", metric=metric)
                assert (int(row["n_valid"]), int(row["n_undefined"])) == (1920, 0)
                vals.append(f'{float(row["median_paired_difference"]):.6f}')
            sensitivity_body.append([label, title, *vals])
    invariant = json.loads(paths[5].read_text())
    assert invariant["max_split_weight_output_abs"] < 1e-12
    assert invariant["max_scalar_shape_balanced_output_abs"] < 1e-12
    return {
        "@@RECOVERY_TABLE@@": table("Table 8.1 · Median per-transcript agreement with K", ["Output", "Pearson ↑", "Spearman ↑", "Shape RMSE ↓"], recovery_body, "recovery-table"),
        "@@PAIRED_TABLE@@": table("Table 8.2 · Arithmetic R minus matched gamma = 1", ["Learned model", "Metric", "Median paired difference", "95% gene-bootstrap interval"], paired_body, "paired-table"),
        "@@SENSITIVITY_TABLE@@": table("Table 9.3 · Effects of frozen-prediction interventions", ["Learned model", "Intervention", "Output-change RMSE", "Delta K Pearson"], sensitivity_body, "sensitivity-table"),
    }, [*paths, *manifests]


def example_checks() -> dict[str, float | int]:
    """Float64-scale checks of the explicitly displayed finite algebraic witnesses."""
    def normal(x):
        mean = math.fsum(x) / len(x)
        assert mean > 0 and all(math.isfinite(v) and v > 0 for v in x)
        return [v / mean for v in x]

    def residual(x, y):
        return max(abs(a - b) for a, b in zip(x, y, strict=True))

    K = [.5, 1., 1.5]
    examples = [([.8, .5, .3], [.2, .5, .7]), ([.8, .4, .2], [.1, .2, .4])]
    for b1, b2 in examples:
        assert all(0 < b <= 1 for b in b1 + b2)
    raw1 = normal([k * (b + c) / 2 for k, b, c in zip(K, *examples[0], strict=True)])
    geom1 = normal([k * math.sqrt(b * c) for k, b, c in zip(K, *examples[0], strict=True)])
    raw2 = normal([k * (b + c) / 2 for k, b, c in zip(K, *examples[1], strict=True)])
    geom2 = normal([k * math.sqrt(b * c) for k, b, c in zip(K, *examples[1], strict=True)])
    assert residual(raw1, K) < 1e-12 and residual(geom1, K) > 1e-3
    assert residual(geom2, K) < 1e-12 and residual(raw2, K) > 1e-3
    assert residual(raw2, [9 / 13, 12 / 13, 18 / 13]) < 1e-12
    mu = [[k * b for k, b in zip(K, row, strict=True)] for row in examples[0]]
    v = [.4, .6]
    pooled = [math.fsum(v[d] * mu[d][i] for d in range(2)) for i in range(3)]
    R = normal(pooled)
    max_error = 0.
    for j in range(2):
        h = normal(mu[j])
        omega = v[j] * math.fsum(mu[j]) / math.fsum(pooled)
        for c in (.1, 1., 10.):
            actual = normal([pooled[i] + (c - 1) * v[j] * mu[j][i] for i in range(3)])
            f = (c - 1) * omega / (1 + (c - 1) * omega)
            expected = [R[i] + f * (h[i] - R[i]) for i in range(3)]
            max_error = max(max_error, residual(actual, expected))
    assert max_error < 1e-12
    return {"three_position_examples": 2, "scale_identity_cases": 6,
            "scale_identity_max_abs_error": max_error,
            "first_exact_recovery_max_abs_error": residual(raw1, K),
            "second_geometric_recovery_max_abs_error": residual(geom2, K)}


def browser_command(chrome: str, directory: Path) -> list[str]:
    return [chrome, "--headless=new", "--no-sandbox", "--disable-gpu",
            "--disable-dev-shm-usage", "--disable-background-networking",
            "--no-first-run", "--no-default-browser-check", f"--user-data-dir={directory}"]


def render(document: str, chrome: str, mathjax: bytes) -> tuple[BeautifulSoup, int]:
    count = len(list(MATH_PATTERN.finditer(document)))
    config = """window.MathJax={tex:{inlineMath:[['$','$']],displayMath:[['$$','$$']]},
svg:{fontCache:'local'},options:{enableAssistiveMml:true},startup:{pageReady:function(){
return MathJax.startup.defaultPageReady().then(function(){
document.documentElement.dataset.mathStatus='complete';});}}};"""
    js = re.sub(r"</script", r"<\\/script", mathjax.decode(), flags=re.IGNORECASE)
    document = document.replace("</head>", f"<script>{config}</script><script>{js}</script></head>")
    with tempfile.TemporaryDirectory(prefix="ribounmix-arithmetic-render-") as directory:
        tmp = Path(directory)
        source = tmp / "input.html"
        source.write_text(document, encoding="utf-8")
        result = subprocess.run(browser_command(chrome, tmp / "chrome") + [
            "--virtual-time-budget=12000", "--dump-dom", source.as_uri()],
            capture_output=True, text=True, timeout=60, check=True)
    tree = BeautifulSoup(result.stdout, "html.parser")
    for script in tree.find_all("script"):
        script.decompose()
    validate(tree, count, OUTPUT.parent)
    if tree.select('script, link[href], [data-mml-node="merror"]'):
        raise ValueError("Runtime dependency or math rendering error in report")
    return tree, count


def browser_qa(document: str, chrome: str, expected_math: int) -> list[dict]:
    """Check desktop/narrow page widths and an isolated, unchanged equation section."""
    checks = []
    js = """
window.addEventListener('load', () => {
const focus=new URL(location.href).searchParams.get('focus');
if(focus){document.querySelector('.hero').style.display='none';
 document.querySelector('nav').style.display='none';
 document.querySelector('.layout').style.display='block';
 const main=document.querySelector('main');main.style.maxWidth='985px';main.style.margin='20px auto';
 for(const el of main.children)el.style.display=el.id===focus?'block':'none';}
const eq=[...document.querySelectorAll('mjx-container[jax="SVG"]')];
const invalid=eq.some(e=>!e.querySelector('svg'));
const out={viewport:innerWidth,bodyWidth:document.documentElement.scrollWidth,
 focus:focus||'top',equations:eq.length,invalidEquation:invalid,
 mathErrors:document.querySelectorAll('mjx-merror,[data-mjx-error],[data-mml-node="merror"]').length,
 runtimeMathJax:typeof MathJax!=='undefined',mathStatus:document.documentElement.dataset.mathStatus};
const node=document.createElement('pre');node.id='document-browser-qa';node.style.display='none';
node.textContent=JSON.stringify(out);document.body.append(node);
});"""
    with tempfile.TemporaryDirectory(prefix="ribounmix-arithmetic-qa-") as directory:
        tmp = Path(directory)
        path = tmp / "qa.html"
        path.write_text(document.replace("</body>", f"<script>{js}</script></body>"))
        for width, focus in [(1440, "top"), (600, "top"), (1440, "conditions")]:
            shot = QA / f"viewport_{width}_{focus}.png"
            url = path.as_uri() + (f"?focus={focus}" if focus != "top" else "")
            result = subprocess.run(browser_command(chrome, tmp / f"chrome-{width}-{focus}") + [
                f"--window-size={width},1300", "--hide-scrollbars", "--virtual-time-budget=1000",
                "--run-all-compositor-stages-before-draw", "--dump-dom", f"--screenshot={shot}", url],
                capture_output=True, text=True, timeout=45, check=True)
            tree = BeautifulSoup(result.stdout, "html.parser")
            node = tree.find(id="document-browser-qa")
            if node is None:
                raise ValueError("Browser QA did not finish")
            report = json.loads(node.get_text())
            assert report["viewport"] == width and report["bodyWidth"] <= width, report
            assert report["equations"] == expected_math and report["mathStatus"] == "complete", report
            assert not any(report[k] for k in ("invalidEquation", "mathErrors", "runtimeMathJax")), report
            checks.append(report)
            print(f"Browser QA passed: {width}px, {focus}", flush=True)
    return checks


def main() -> None:
    start, started = time.monotonic(), datetime.now(timezone.utc).isoformat()
    replacements, evidence = authenticated_tables()
    inputs = [SOURCE, Path(__file__).resolve(), ROOT / "analyses/render_ribounmix_model_proposals.py", *evidence]
    hashes = [{"path": str(p.relative_to(ROOT)), "sha256": sha(p)} for p in inputs]
    document = SOURCE.read_text()
    for token, value in {"@@BASE_STYLE@@": STYLE, **replacements}.items():
        if document.count(token) != 1:
            raise ValueError(f"Expected one template slot: {token}")
        document = document.replace(token, value)
    if re.search(r"@@[A-Z_]+@@", document):
        raise ValueError("Unfilled report template slot")
    examples = example_checks()
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        raise FileNotFoundError("Existing Chrome/Chromium is required to render offline mathematics")
    cache = Path(tempfile.gettempdir()) / "ribounmix_mathjax_3.2.2_tex-svg.js"
    if not cache.exists():
        print("Fetching the existing pinned MathJax build-time asset", flush=True)
        with urlopen(MATHJAX_URL, timeout=40) as response:
            cache.write_bytes(response.read())
    mathjax = cache.read_bytes()
    if hashlib.sha256(mathjax).hexdigest() != MATHJAX_SHA256:
        raise ValueError("Pinned MathJax asset checksum mismatch")
    tree, count = render(document, chrome, mathjax)
    rendered = str(tree) + "\n"
    OUTPUT.write_text(rendered, encoding="utf-8")
    QA.mkdir(parents=True, exist_ok=True)
    checks = browser_qa(rendered, chrome, count)
    (QA / "browser_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    for entry in hashes:
        entry["sha256_after"] = sha(ROOT / entry["path"])
        assert entry["sha256"] == entry["sha256_after"]
    git = lambda *args: subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    manifest = {
        "schema_version": 1, "claim_id": "ribounmix_v2_arithmetic_document_qa_20261013",
        "repository": {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))},
        "command": shlex.join([sys.executable, *sys.argv]),
        "environment": {"software": [f"Python {platform.python_version()}", f"beautifulsoup4 {bs4.__version__}",
                         subprocess.run([chrome, "--version"], capture_output=True, text=True, check=True).stdout.strip(),
                         "MathJax 3.2.2; pinned SHA256 " + MATHJAX_SHA256],
                        "hardware": platform.platform() + "; CPU/browser document rendering; no GPU training"},
        "mathematics": {
            "assertion_tested": "Document tables reproduce authenticated saved summaries; two displayed algebraic examples and six scale-identity cases pass; equations and links render.",
            "coefficient_domain": "IEEE-754 double precision for example QA; saved CSV decimals for tables",
            "conventions": "Positive mean-one interior profiles; fixed positive scalar exposures; native reference weights for main comparisons",
            "inputs": hashes,
            "bounds": {"test_genes_in_reused_summaries": 1920, "panel_datasets": 16, "depth": 20, "training_seed": 42,
                       "primary_metric_cells": 18, "paired_rows": 6, "sensitivity_rows": 8, "rendered_equations": count,
                       "example_checks": examples, "browser_cases": checks},
            "non_claims": ["No new scientific aggregation, training, or seed validation", "No proof that arithmetic always improves K", "No real-biological identifiability claim"]},
        "randomness": {"used": False, "generator": "", "seed": None},
        "run": {"started_at": started, "runtime_seconds": time.monotonic() - start, "exit_status": 0},
        "outputs": [{"path": str(p.relative_to(ROOT)), "sha256": sha(p)} for p in
                    [OUTPUT, QA / "browser_checks.json", *sorted(QA.glob("viewport_*.png"))]],
        "checks": ["All selected numerical evidence hashes match their prior manifests", "Input hashes unchanged during document generation",
                   "Main, paired, and sensitivity table source rows have 1920 valid genes", "Two three-position examples and six scalar identities pass at 1e-12",
                   "Every equation has SVG and accessible MathML; no runtime scripts", "Local anchors and evidence links resolve",
                   "Desktop, narrow-screen, and equation-section browser QA passed"],
        "result": "Documentation and finite example QA passed; scientific conclusions remain conditional as stated in the report",
        "residual_risks": ["Self-review is not an independent mathematical referee audit", "Gene-bootstrap intervals exclude training-seed and simulator uncertainty",
                           "Legacy v1 document manifest records hashes but is not a bounded v2 experiment-runner record",
                           "Historical source changes limit exact retraining reproduction; this build reuses frozen evidence"]}
    (QA / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(f"Created {OUTPUT.relative_to(ROOT)}; {count} offline equations; saved source-derived tables and QA manifest", flush=True)


if __name__ == "__main__":
    main()
