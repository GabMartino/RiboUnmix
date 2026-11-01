#!/usr/bin/env python3
"""Build the recovery breakdown with offline math and evidence-derived SVGs.

Only documentation and optional browser-QA artifacts are written. This command
does not modify models, regenerate counts, fit parameters, or run training.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bs4 import BeautifulSoup
from analyses.render_ribounmix_model_proposals import markup, render, validate

SOURCE = ROOT / "Docs/RiboUnmixv2_recovery_breakdown.md"
DESTINATION = SOURCE.with_suffix(".html")
EVIDENCE = ROOT / "Docs/assets/ribounmix_v2_recovery_audit_20261010"
PANELS = [
    ("proposal1_end_motifs", "Fragment-end motifs"),
    ("proposal2_variable_fragments", "Variable fragment lengths"),
    ("proposal3_length_gc_pair", "Length, GC and motif-pair effects"),
    ("proposal4_protocol_families", "Shared and protocol-specific effects"),
    ("all16", "All 16 settings"),
]
EXTRA_CSS = """
.summary-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:28px 0}
.summary-grid>div{background:#f1f6f8;border:1px solid #dce7ea;border-radius:10px;padding:16px}
.summary-grid strong,.summary-grid span{display:block}.summary-grid strong{color:#142941;font-size:15px}
.summary-grid span{margin-top:7px;color:#526476;font-size:14px;line-height:1.45}
figure.audit-figure{margin:26px 0;padding:16px 14px;background:#fbfcfd;border:1px solid #dce2e6;border-radius:12px}
.plot-scroll{max-width:100%;overflow-x:auto}.audit-figure svg{display:block;width:100%;min-width:650px;height:auto}
.audit-figure figcaption{font-size:13px;line-height:1.5;color:#526476;margin-top:10px}
@media(max-width:700px){.summary-grid{grid-template-columns:1fr}}
@media print{.summary-grid{grid-template-columns:repeat(3,minmax(0,1fr))}
figure.audit-figure{break-inside:avoid}.audit-figure svg{min-width:0}}
"""


def load_evidence() -> dict:
    """Authenticate the immutable archive before displaying its numbers."""
    archive = json.loads((EVIDENCE / "archive_index.json").read_text())
    for item in archive["files"]:
        path = EVIDENCE / item["archived_path"]
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != item["sha256"]:
            raise ValueError(f"Archived evidence changed: {path}")
    data = json.loads((EVIDENCE / "diagnostics.json").read_text())
    if data["n_transcripts"] != 1920 or len(data["summaries"]) != 30:
        raise ValueError("The report expects the audited fixed 1,920-transcript cohort")
    return data


def scores(data: dict, panel: str, method: str, target: str = "q_hat") -> dict:
    rows = [r for r in data["summaries"]
            if (r["panel"], r["method"], r["target"]) == (panel, method, target)]
    if len(rows) != 1 or rows[0]["n_defined"] != [1920] * 4:
        raise ValueError(f"Missing or ambiguous diagnostic row: {panel}/{method}/{target}")
    return rows[0]["median"]


def text(x: float, y: float, value: str, **attrs) -> str:
    extra = " ".join(f'{key.replace("_", "-")}="{html.escape(str(v), quote=True)}"'
                     for key, v in attrs.items())
    return f'<text x="{x:.2f}" y="{y:.2f}" {extra}>{html.escape(value)}</text>'


def svg_start(name: str, title: str, description: str) -> list[str]:
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 355" '
            f'role="img" aria-labelledby="{name}-title {name}-desc" data-audit-plot="{name}" '
            'font-family="system-ui, sans-serif" font-size="13" fill="#182536">',
            f'<title id="{name}-title">{html.escape(title)}</title>',
            f'<desc id="{name}-desc">{html.escape(description)}</desc>']


def reference_figure(data: dict) -> str:
    """Full 0–1 PCC axis; no error bars or trained-model interpretation."""
    left, width = 324.0, 474.0
    svg = svg_start("reference-pcc", "Biological pair-mean recovery from exact generating means",
        "Median transcript PCC on 1,920 fixed test transcripts. For each capture panel, "
        "the relative-only exact-fit reference H has lower median PCC than the arithmetic average. "
        "These are generating-mean diagnostics, not trained predictions.")
    for j, (label, color) in enumerate([("Relative-only exact-fit H", "#c25635"),
                                       ("Arithmetic average", "#087f78")]):
        x = 318 + 280*j
        svg += [f'<rect x="{x}" y="13" width="14" height="10" rx="2" fill="{color}"/>',
                text(x+21, 23, label)]
    for tick in range(6):
        x = left + width*tick/5
        svg += [f'<line x1="{x}" x2="{x}" y1="45" y2="303" stroke="#dce2e6"/>',
                text(x, 326, f"{tick/5:.1f}", text_anchor="middle", fill="#526476")]
    for j, (panel, label) in enumerate(PANELS):
        y = 62 + 50*j
        svg.append(text(left-16, y+13, label, text_anchor="end"))
        for offset, method, color in [(0, "relative_only_exact_fit", "#c25635"),
                                      (17, "raw_mean_of_generating_means", "#087f78")]:
            value = scores(data, panel, method)["pcc"]
            if not 0 <= value <= 1:
                raise ValueError("Figure scale must be revised for a nonpositive PCC")
            svg += [f'<rect x="{left}" y="{y+offset}" width="{width*value:.4f}" height="11" rx="2" fill="{color}"/>',
                    text(left+width*value+7, y+offset+10, f"{value:.3f}", fill=color)]
    svg += [text(left+width/2, 350, "Median PCC with the biological pair mean", text_anchor="middle"), "</svg>"]
    return ('<figure class="audit-figure"><div class="plot-scroll">' + ''.join(svg) +
            '</div><figcaption>The full horizontal scale is 0 to 1. Values are medians across transcripts; '
            'no training or confidence interval is represented. The table above provides the same values.</figcaption></figure>')


def capacity_figure(data: dict) -> str:
    """Show explained and residual log-bias energy on a full percentage axis."""
    left, width = 324.0, 474.0
    svg = svg_start("shared-capacity", "Capacity of the current two-feature shared technical head",
        "Oracle least-squares approximation with equal transcript weight. Only 0.51 to 5.23 percent "
        "of the true shared log-bias energy is represented by the current two features; "
        "the all-16 value is 3.42 percent. This is an in-cohort capacity test, not prediction performance.")
    for j, (label, color) in enumerate([("Represented by two features", "#087f78"),
                                       ("Residual shared log bias", "#dbe4ec")]):
        x = 310 + 292*j
        svg += [f'<rect x="{x}" y="13" width="14" height="10" rx="2" fill="{color}"/>',
                text(x+21, 23, label)]
    rows = {r["panel"]: r for r in data["shared_head_capacity"]["panels"]}
    for j, (panel, label) in enumerate(PANELS):
        y = 69 + 46*j
        fraction = rows[panel]["fraction_energy_explained"]
        if not 0 <= fraction <= 1:
            raise ValueError("Invalid explained-energy fraction")
        svg += [text(left-16, y+13, label, text_anchor="end"),
                f'<rect x="{left}" y="{y}" width="{width}" height="18" rx="3" fill="#dbe4ec"/>',
                f'<rect x="{left}" y="{y}" width="{width*fraction:.4f}" height="18" fill="#087f78"/>',
                text(left+width+9, y+14, f"{100*fraction:.2f}%", fill="#087f78", font_weight="700")]
    for tick in range(6):
        svg.append(text(left+width*tick/5, 321, f"{20*tick}%", text_anchor="middle", fill="#526476"))
    svg += [text(left+width/2, 348, "Fraction of shared log-bias squared energy", text_anchor="middle"), "</svg>"]
    return ('<figure class="audit-figure"><div class="plot-scroll">' + ''.join(svg) +
            '</div><figcaption>Gray is the residual after the best possible global two-feature fit on this cohort. '
            'It is not missing count variance or a percentage of biological recovery error.</figcaption></figure>')


def validate_tables(document: BeautifulSoup, data: dict) -> None:
    """Reject numeric drift between narrative tables and archived evidence."""
    reference = capacity = aggregate = None
    for table in document.select("table"):
        headers = [cell.get_text(" ", strip=True) for cell in table.select("thead th")]
        if len(headers) == 3 and headers[1].startswith("PCC of exact-fit H"):
            reference = table
        if len(headers) == 4 and headers[1] == "True shared log-bias RMS":
            capacity = table
        if len(headers) == 3 and headers[0] == "Median transcript metric against q̂":
            aggregate = table
    if reference is None or capacity is None or aggregate is None:
        raise ValueError("Missing principal evidence tables")
    capacity_rows = {r["panel"]: r for r in data["shared_head_capacity"]["panels"]}
    for table, kind in [(reference, "reference"), (capacity, "capacity")]:
        actual = [[cell.get_text(" ", strip=True) for cell in row.find_all("td")]
                  for row in table.select("tbody tr")]
        expected = []
        for panel, label in PANELS:
            if kind == "reference":
                expected.append([label] + [f'{scores(data, panel, method)["pcc"]:.3f}'
                    for method in ("relative_only_exact_fit", "raw_mean_of_generating_means")])
            else:
                r = capacity_rows[panel]
                expected.append([label, f'{r["shared_log_bias_rms"]:.3f}',
                    f'{r["best_two_feature_residual_rms"]:.3f}', f'{100*r["fraction_energy_explained"]:.2f}%'])
        if actual != expected:
            raise ValueError(f"The {kind} table does not match the archived diagnostic")
    actual = [[cell.get_text(" ", strip=True) for cell in row.find_all("td")]
              for row in aggregate.select("tbody tr")]
    metrics = [("PCC", "pcc"), ("Spearman", "spearman"),
               ("Top-10% site recall", "top10_recall"), ("Mean-one profile RMSE", "unit_mean_rmse")]
    expected = [[label] + [f'{scores(data, "all16", method)[key]:.3f}'
                for method in ("relative_only_exact_fit", "raw_mean_of_generating_means")]
                for label, key in metrics]
    if actual != expected:
        raise ValueError("The all-16 metric table does not match the archived diagnostic")


def build() -> Path:
    data = load_evidence()
    render(SOURCE, DESTINATION, None)
    document = BeautifulSoup(DESTINATION.read_text(), "html.parser")
    document.select_one(".eyebrow").string = "RiboUnmix v2 · Recovery and identifiability audit"
    document.select_one(".hero p").string = (
        "10 October 2026 · Mathematical derivations and 1,920-transcript diagnostics · Not trained-model results")
    style = document.new_tag("style")
    style.string = EXTRA_CSS
    document.head.append(style)
    for slot, figure in [("reference-figure-slot", reference_figure(data)),
                         ("capacity-figure-slot", capacity_figure(data))]:
        document.find(id=slot).replace_with(BeautifulSoup(figure, "html.parser"))
    count = markup(SOURCE.read_text())[2]
    validate(document, count, DESTINATION.parent)
    validate_tables(document, data)
    if document.find_all("script") or document.find_all("link", href=True):
        raise ValueError("The report must remain readable without runtime dependencies")
    DESTINATION.write_text(str(document) + "\n", encoding="utf-8")
    print(f"Checked three evidence tables, two embedded SVG plots, {count} offline equations, and all links")
    return DESTINATION


def browser_check(path: Path, output: Path) -> None:
    """Exercise actual Chrome layouts; temporary injection leaves report intact."""
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        raise FileNotFoundError("Chrome is required for browser layout checks")
    output.mkdir(parents=True, exist_ok=False)
    document = BeautifulSoup(path.read_text(), "html.parser")
    base = document.new_tag("base", href=path.as_uri())
    document.head.insert(0, base)
    check = document.new_tag("script")
    check.string = """
window.addEventListener('load', () => {
 const focus = new URL(location.href).searchParams.get('focus');
 if (focus) {
   const figure = document.querySelector('svg[data-audit-plot="' + focus + '"]').closest('figure');
   // Isolate an unchanged figure at the report's desktop reading width.
   // Headless screenshot mode may not rasterize far-offscreen scrolled tiles.
   document.querySelector('.hero').style.display = 'none';
   document.querySelector('nav').style.display = 'none';
   document.querySelector('.layout').style.display = 'block';
   const main = document.querySelector('main');
   main.style.maxWidth = '985px'; main.style.margin = '20px auto';
   for (const child of main.children) child.style.display = child === figure ? 'block' : 'none';
 }
 const equations = Array.from(document.querySelectorAll('mjx-container[jax="SVG"]'));
 const ids = new Set(Array.from(document.querySelectorAll('[id]')).map(e => e.id));
 const report = {
   viewport: window.innerWidth, bodyWidth: document.documentElement.scrollWidth,
   focus: focus || 'top', renderMode: focus ? 'isolated-unchanged-figure' : 'whole-report',
   mathStatus: document.documentElement.dataset.mathStatus, equations: equations.length,
   invalidEquation: equations.some(e => !e.querySelector('svg') || (!focus && e.getBoundingClientRect().height <= 0)),
   mathErrors: document.querySelectorAll('mjx-merror, [data-mjx-error]').length,
   brokenAnchors: Array.from(document.querySelectorAll('a[href^="#"]')).filter(a => !ids.has(a.getAttribute('href').slice(1))).length,
   plots: document.querySelectorAll('svg[data-audit-plot]').length,
   runtimeMathJax: typeof MathJax !== 'undefined'
 };
 const result = document.createElement('pre'); result.id = 'browser-validation-report';
 result.style.display = 'none'; result.textContent = JSON.stringify(report); document.body.appendChild(result);
});
"""
    document.body.append(check)
    reports = []
    with tempfile.TemporaryDirectory(prefix="v2-recovery-browser-") as tmp:
        html_path = Path(tmp) / "report.html"
        html_path.write_text(str(document))
        cases = [(1440, "top"), (600, "top"), (500, "top"),
                 (1440, "reference-pcc"), (1440, "shared-capacity")]
        for width, focus in cases:
            url = html_path.as_uri() + (f"?focus={focus}" if focus != "top" else "")
            command = [chrome, "--headless=new", "--no-sandbox", "--disable-gpu",
                       "--disable-dev-shm-usage", "--disable-background-networking",
                       "--run-all-compositor-stages-before-draw",
                       "--no-first-run", "--no-default-browser-check", "--hide-scrollbars",
                       f"--user-data-dir={tmp}/chrome-{width}-{focus}", f"--window-size={width},1300",
                       "--virtual-time-budget=1000", "--dump-dom",
                       f"--screenshot={output / f'viewport_{width}_{focus}.png'}", url]
            result = subprocess.run(command, capture_output=True, text=True, timeout=45)
            if result.returncode:
                raise RuntimeError(result.stderr[-2000:])
            tree = BeautifulSoup(result.stdout, "html.parser")
            node = tree.find(id="browser-validation-report")
            if node is None:
                raise RuntimeError("Browser checks did not finish")
            report = json.loads(node.string)
            reports.append(report)
            (output / "browser_checks.json").write_text(json.dumps(reports, indent=2) + "\n")
            if (report["viewport"] != width or report["bodyWidth"] > report["viewport"] or report["mathStatus"] != "complete"
                    or report["invalidEquation"] or report["mathErrors"] or report["brokenAnchors"]
                    or report["plots"] != 2 or report["runtimeMathJax"]):
                raise RuntimeError(f"Browser validation failed: {report}")
            print(f"Browser requested={width}, actual={report['viewport']}: "
                  f"{focus}, all checks passed ({report['equations']} equations)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser-output", type=Path, help="Optional NEW directory for browser QA artifacts")
    args = parser.parse_args()
    destination = build()
    if args.browser_output:
        browser_check(destination, args.browser_output.resolve())


if __name__ == "__main__":
    main()
