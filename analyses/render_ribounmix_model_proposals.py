#!/usr/bin/env python3
"""Format the proposal Markdown as standalone HTML with offline SVG mathematics.

This renderer reads documentation only. MathJax 3.2.2 is used at build time,
then its JavaScript is removed. The scientific Markdown is the single source.
Requires the repository's existing markdown/bs4 packages and Google Chrome.
"""
from __future__ import annotations

import argparse
import hashlib
import html
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.request import urlopen

from bs4 import BeautifulSoup
import markdown

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Docs/RiboUnmix_scale_and_identifiability_proposals.md"
MATHJAX_URL = "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg.js"
MATHJAX_SHA256 = "d4295dc33744836935c1399feece5159577b34c5c8ffb9f1c6324cd82e03a882"
MATH_PATTERN = re.compile(r"\$\$(.*?)\$\$|\$([^$\n]+)\$", re.DOTALL)

STYLE = """
:root{--ink:#182536;--muted:#59687a;--paper:#f6f5f1;--line:#dce2e6;
--navy:#142941;--teal:#087f78;--blue:#0072b2;--orange:#d55e00}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;background:var(--paper);color:var(--ink);
font:17px/1.68 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
.hero{background:var(--navy);color:white;padding:40px max(24px,calc((100vw - 1240px)/2)) 36px}
.eyebrow{font-size:13px;text-transform:uppercase;letter-spacing:.12em;color:#9fe4d8;font-weight:750}
h1{font-size:clamp(28px,3.4vw,43px);line-height:1.16;max-width:1000px;margin:12px 0 18px;letter-spacing:-.025em}
.hero p{color:#e0ebf3;margin:0;font-size:15px}.hero a{color:#b2e7f0}
.layout{max-width:1300px;margin:auto;padding:28px 25px 75px;display:grid;
grid-template-columns:230px minmax(0,1fr);gap:34px}
nav{position:sticky;top:22px;align-self:start;max-height:calc(100vh - 44px);overflow:auto;
font-size:14px;line-height:1.5;padding:8px 0}
nav .nav-title{font-weight:750;color:var(--muted);padding:0 10px 9px}
nav ul{list-style:none;padding:0;margin:0}nav ul ul{display:none}
nav a{display:block;padding:8px 10px;border-radius:8px;text-decoration:none;color:#37516b}
nav a:hover{background:#e3ebed}main{min-width:0;background:white;border:1px solid var(--line);
border-radius:14px;padding:30px 34px;box-shadow:0 3px 16px #19314807}
h2{font-size:25px;line-height:1.28;color:var(--navy);margin:48px 0 18px;
padding-top:18px;border-top:1px solid var(--line);scroll-margin-top:22px}
h2:first-of-type{margin-top:30px}h3{font-size:20px;line-height:1.35;margin:30px 0 12px;color:#26465d;scroll-margin-top:22px}
p{margin:13px 0 18px}a{color:#006b95;text-underline-offset:3px}li{margin:7px 0}
ul,ol{padding-left:25px}.callout{padding:17px 20px;border-left:4px solid var(--teal);
background:#e8f4f1;border-radius:0 10px 10px 0}.proof{border-color:var(--blue);background:#edf6fc}
.equation{overflow-x:auto;overflow-y:hidden;padding:9px 15px;margin:20px 0;
background:#f4f7fa;border:1px solid #e5ebf0;border-radius:9px;font-size:1.04em}
.table-scroll{overflow-x:auto;margin:22px 0}table{width:100%;border-collapse:collapse;font-size:14px;line-height:1.5}
th,td{text-align:left;vertical-align:top;padding:11px 12px;border-bottom:1px solid var(--line)}
th{background:#edf3f6;color:#233d51;font-weight:750}tbody tr:nth-child(even){background:#fbfcfd}
th:first-child,td:first-child{min-width:120px}code{font-size:.88em;overflow-wrap:anywhere;
font-family:ui-monospace,SFMono-Regular,Consolas,monospace;background:#edf1f4;padding:2px 4px;border-radius:4px}
pre{overflow:auto;background:#edf1f4;border-radius:8px;padding:16px;font-size:14px}pre code{padding:0}
.footer{margin-top:40px;border-top:1px solid var(--line);padding-top:18px;color:var(--muted);font-size:13px}
svg{max-width:none}mjx-container[jax="SVG"][display="true"]{margin:.6em 0!important}
@media(max-width:1000px){.layout{grid-template-columns:1fr;padding:20px 16px 50px}nav{position:static;
max-height:none;background:#eef2f3;border-radius:10px;padding:15px}nav ul{columns:2}main{padding:25px}}
@media(max-width:600px){body{font-size:16px}.hero{padding:30px 20px}nav ul{columns:1}main{padding:20px 17px}
h2{font-size:23px}h3{font-size:19px}.equation{padding:8px}}
@media print{body{background:white;font-size:11pt}.hero{background:white;color:var(--ink);padding:0 0 15px}
.hero p,.hero a,.eyebrow{color:var(--muted)}.layout{display:block;padding:0}nav{display:none}
main{border:0;padding:0;box-shadow:none}h2,h3{break-after:avoid}.equation{break-inside:avoid;background:white}
table{font-size:9pt}a{color:inherit}.footer{font-size:9pt}}
"""


def markup(source: str) -> tuple[str, str, int]:
    """Protect TeX from Markdown processing; return body, TOC, equation count."""
    equations: list[tuple[str, bool]] = []

    def protect(match: re.Match[str]) -> str:
        display = match.group(1) is not None
        tex = match.group(1) if display else match.group(2)
        equations.append((tex.strip(), display))
        return f"RBUMATHPLACEHOLDER{len(equations)-1}END"

    protected = MATH_PATTERN.sub(protect, source)
    md = markdown.Markdown(extensions=["tables", "fenced_code", "toc"])
    body = md.convert(protected)
    for index, (tex, display) in enumerate(equations):
        token = f"RBUMATHPLACEHOLDER{index}END"
        if display:
            node = '<div class="equation">$$' + html.escape(tex) + '$$</div>'
            body = body.replace(f"<p>{token}</p>", node)
        else:
            body = body.replace(token, '<span class="inline-math">$' + html.escape(tex) + '$</span>')
    if "RBUMATHPLACEHOLDER" in body:
        raise ValueError("A TeX placeholder was not replaced")
    return body, md.toc, len(equations)


def validate(document: BeautifulSoup, expected_math: int, base: Path) -> None:
    """Check rendered mathematics, anchors, and local evidence links."""
    if document.html.get("data-math-status") != "complete":
        raise ValueError("MathJax did not complete equation rendering")
    if document.select('mjx-merror, [data-mjx-error]'):
        raise ValueError("A displayed formula contains a MathJax error")
    containers = document.select('mjx-container[jax="SVG"]')
    if len(containers) != expected_math or any(not x.find("svg") for x in containers):
        raise ValueError(f"Expected {expected_math} rendered equations; found {len(containers)}")
    if len(document.select("mjx-assistive-mml")) != expected_math:
        raise ValueError("Accessible MathML was not generated for every equation")
    ids = [tag["id"] for tag in document.select("[id]")]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate HTML or SVG IDs")
    for link in document.find_all("a", href=True):
        href = link["href"]
        if href.startswith("#"):
            if href[1:] not in ids:
                raise ValueError(f"Missing local anchor: {href}")
        elif "://" not in href and not (base / href.split("#")[0]).exists():
            raise FileNotFoundError(f"Missing document/evidence link: {href}")


def render(source: Path, destination: Path, mathjax_js: Path | None) -> None:
    source_text = source.read_text(encoding="utf-8")
    body, toc, count = markup(source_text)
    tree = BeautifulSoup(body, "html.parser")
    title = tree.h1.get_text()
    title_id = tree.h1["id"]
    tree.h1.decompose()
    for table in tree.find_all("table"):
        wrapper = tree.new_tag("div", attrs={"class": "table-scroll"})
        table.wrap(wrapper)
    for p in tree.find_all("p"):
        text = p.get_text()
        if text.startswith("Recommendation."):
            p["class"] = "callout"
        elif text.startswith("Proved consequence.") or text.startswith("Proved consequence:"):
            p["class"] = "callout proof"
    toc_tree = BeautifulSoup(toc, "html.parser")
    top = toc_tree.select_one(".toc > ul > li > ul")
    if top is None:
        raise ValueError("Unexpected Markdown table-of-contents structure")

    if mathjax_js is None:
        mathjax_js = Path(tempfile.gettempdir()) / "ribounmix_mathjax_3.2.2_tex-svg.js"
        if not mathjax_js.exists():
            with urlopen(MATHJAX_URL, timeout=45) as response:
                mathjax_js.write_bytes(response.read())
    js = mathjax_js.read_bytes()
    if hashlib.sha256(js).hexdigest() != MATHJAX_SHA256:
        raise ValueError("Pinned MathJax SHA-256 differs")
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        raise FileNotFoundError("Google Chrome or Chromium is required at build time")
    escaped_js = re.sub(r"</script", r"<\\/script", js.decode(), flags=re.IGNORECASE)
    config = """window.MathJax={tex:{inlineMath:[['$','$']],displayMath:[['$$','$$']]},
svg:{fontCache:'local'},options:{enableAssistiveMml:true},startup:{pageReady:function(){
return MathJax.startup.defaultPageReady().then(function(){
document.documentElement.dataset.mathStatus='complete';});}}};"""
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    template = f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="source-sha256" content="{source_hash}">
<meta name="math-renderer" content="MathJax 3.2.2, pre-rendered SVG and MathML">
<title>{html.escape(title)}</title><style>{STYLE}</style>
<script>{config}</script><script>{escaped_js}</script></head><body>
<header class="hero" id="{title_id}"><div class="eyebrow">Research proposal · mathematical diagnosis</div>
<h1>{html.escape(title)}</h1><p>8 October 2026 · Saved seed-42 evidence · Proposed models have not been trained</p>
<p><a href="{html.escape(source.name)}">Markdown source</a> · Equations remain readable offline</p></header>
<div class="layout"><nav aria-label="Document sections"><div class="nav-title">Contents</div>{top}</nav>
<main>{tree}<p class="footer">Generated from the paired Markdown document. All {count} equations
are pre-rendered SVG with accessible MathML. No JavaScript or network access is needed to read this file.
The linked evidence files remain repository-relative.</p></main></div></body></html>'''
    with tempfile.TemporaryDirectory(prefix="ribounmix-proposal-html-") as tmp:
        path = Path(tmp) / "input.html"
        path.write_text(template, encoding="utf-8")
        command = [chrome, "--headless=new", "--no-sandbox", "--disable-gpu",
                   "--disable-dev-shm-usage", "--disable-background-networking",
                   "--no-first-run", "--no-default-browser-check",
                   f"--user-data-dir={tmp}/chrome", "--virtual-time-budget=12000",
                   "--dump-dom", path.as_uri()]
        result = subprocess.run(command, capture_output=True, text=True, timeout=90)
        if result.returncode:
            raise RuntimeError(result.stderr[-2000:])
        output = BeautifulSoup(result.stdout, "html.parser")
        # The proposed HTML output must exist for its own Markdown link to resolve.
        for script in output.find_all("script"):
            script.decompose()
        # Validation of the Markdown's paired-HTML link refers to this destination.
        for link in output.find_all("a", href=True):
            if link["href"] == destination.name:
                link["href"] = "#" + title_id
        validate(output, count, destination.parent)
        if output.find_all("script") or output.find_all("link", href=True):
            raise ValueError("A runtime script or external stylesheet remains")
        destination.write_text(str(output) + "\n", encoding="utf-8")
    print(f"Created {destination.relative_to(ROOT)}")
    print(f"Validated {count} SVG equations with MathML; all local links/anchors resolve")
    print(f"Markdown SHA-256: {source_hash}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mathjax-js", type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    destination = (args.output or source.with_suffix(".html")).resolve()
    render(source, destination, args.mathjax_js)


if __name__ == "__main__":
    main()
