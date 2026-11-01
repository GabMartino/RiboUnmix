"""Exercise the capture manual in local Chrome at desktop and narrow viewports.

This is browser QA, not a scientific recovery experiment. The existing control
checks are injected into a temporary copy; repository HTML and datasets stay put.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
MANUAL = ROOT / "Docs/TODO/RiboUnmix_synthetic_capture_data_manual.html"
CHECKS = ROOT / "Tests/capture_playground_browser_check.js"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New directory for browser reports and screenshots")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if chrome is None:
        raise FileNotFoundError("Google Chrome or Chromium is needed for browser QA")
    # Reuse the pinned local MathJax fetched by the existing manual renderer.
    mathjax = Path(tempfile.gettempdir()) / "ribounmix_mathjax_3.2.2_tex-svg.js"
    if not mathjax.is_file():
        raise FileNotFoundError("Run analyses/render_synthetic_tasep_capture_manual.py first for local MathJax")
    document = BeautifulSoup(MANUAL.read_text(), "html.parser")
    base = document.new_tag("base", href=MANUAL.as_uri())
    document.head.insert(0, base)
    external = document.find("script", src=True)
    del external["src"]
    del external["defer"]
    external.string = mathjax.read_text().replace("</script", "<\\/script")
    checks = document.new_tag("script")
    checks.string = CHECKS.read_text()
    document.body.append(checks)
    reports = []
    with tempfile.TemporaryDirectory(prefix="capture-browser-qa-") as tmp:
        html = Path(tmp) / "manual.html"
        html.write_text(str(document))
        for width in (1440, 600):
            command = [chrome, "--headless=new", "--no-sandbox", "--disable-gpu",
                       "--disable-dev-shm-usage", "--disable-background-networking",
                       "--run-all-compositor-stages-before-draw",
                       "--no-first-run", "--no-default-browser-check", "--hide-scrollbars",
                       f"--user-data-dir={tmp}/chrome-{width}", f"--window-size={width},1600",
                       "--virtual-time-budget=12000", "--dump-dom",
                       f"--screenshot={output / f'viewport_{width}.png'}", html.as_uri()]
            result = subprocess.run(command, capture_output=True, text=True, timeout=60)
            if result.returncode:
                raise RuntimeError(result.stderr[-2000:])
            tree = BeautifulSoup(result.stdout, "html.parser")
            report_tag = tree.find(id="browser-validation-report")
            if report_tag is None:
                raise RuntimeError(f"Browser checks did not finish at viewport {width}")
            report = json.loads(report_tag.string)
            reports.append(report)
            (output / "browser_checks.json").write_text(json.dumps(reports, indent=2) + "\n")
            if (report.get("failure") or report.get("errors")
                    or report.get("mathStatus") != "complete"
                    or report["bodyWidth"] > report["viewport"]):
                raise RuntimeError(f"Browser check failed at {width}: {report}")
            print(f"Viewport {width}: {len(report['checks'])} checks passed; "
                  f"{report['math']} rendered equations", flush=True)


if __name__ == "__main__":
    main()
