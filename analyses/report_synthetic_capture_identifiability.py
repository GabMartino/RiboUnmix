#!/usr/bin/env python3
"""Explain the finalized capture-identifiability audit from compact scalar files.

No models, checkpoints, or position-level prediction arrays are loaded. The
scientific claims distinguish exact algebra, finite-cohort evidence, and proposed
experiments. Run after audit_synthetic_capture_identifiability.py.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "proposal1_end_motifs": "Fixed fragment ends",
    "proposal2_variable_fragments": "Variable fragment boundaries",
    "proposal3_length_gc_pair": "Length, GC and end interactions",
    "proposal4_protocol_families": "Shared and protocol-family effects",
}


def table(headers: list[str], records: list[list[str]]) -> str:
    def cells(tag: str, values: list[str]) -> str:
        return "".join(f"<{tag}>{html.escape(value)}</{tag}>" for value in values)
    return ('<div class="table"><table><thead><tr>' + cells("th", headers)
            + "</tr></thead><tbody>" + "".join("<tr>" + cells("td", row) + "</tr>"
                                                for row in records)
            + "</tbody></table></div>")


def render(audit: Path, replace_report: bool = False) -> None:
    metrics = audit / "metrics"
    paths = [metrics / name for name in ("profile_summary.csv", "oracle_summary.csv",
                                         "raw_score_bounds.csv", "validation.json", "memory_log.csv")]
    profile, oracle, bounds = [pd.read_csv(path) for path in paths[:3]]
    validation = json.loads(paths[3].read_text())
    memory = pd.read_csv(paths[4])
    previous = audit.parent / "matched_mass_ablation_20261007/metrics/summary.csv"
    prior = pd.read_csv(previous)
    index = ["panel", "depth", "mass_conservation", "mean_correction"]
    old = prior.pivot(index=index, columns="metric", values="median")
    new = profile.set_index(index)
    overlap = ["L_K_pcc", "L_H_pcc", "L_K_rmse", "L_H_rmse"]
    delta = (new[overlap] - old.loc[new.index, overlap]).abs().to_numpy()
    if len(new) != 48 or not np.isfinite(delta).all() or delta.max() > 1e-10:
        raise ValueError("New diagnostics disagree with the finalized matched analysis")

    def select(panel: str, mass: bool, correction: str) -> pd.Series:
        return new.loc[(panel, 20., mass, correction)]

    recovery, pooling, residual = [], [], []
    for panel, label in LABELS.items():
        o = oracle.set_index("panel").loc[panel]
        n, f, u = select(panel, True, "learned"), select(panel, False, "learned"), select(panel, True, "unity")
        recovery.append([label] + [f"{v:.4f}" for v in
            (o.H_K_pcc, n.L_H_pcc, n.L_K_pcc, f.L_K_pcc, u.L_K_pcc)])
        pooling.append([label] + [f"{v:.4f}" for v in
            (o.arithmetic_K_pcc, o.H_K_pcc, o.arithmetic_K_rmse, o.H_K_rmse)])
        residual.append([label, f"{n.L_H_centered_log_rmse:.4f}",
                         f"{n.H_K_centered_log_rmse:.4f}",
                         f"{100*n.L_H_over_H_K_centered_log_rmse:.1f}%",
                         f"{100*o.common_capture_energy_fraction:.1f}%"])

    def link(path: Path, label: str) -> str:
        if not path.exists():
            raise FileNotFoundError(path)
        return f'<a href="{html.escape(os.path.relpath(path, audit), quote=True)}">{html.escape(label)}</a>'

    source_links = [link(ROOT / name, name) for name in (
        "run_synthetic_capture_bias.py", "Utils/synthetic_capture_features.py",
        "run_synthetic_capture_experiments.py", "Models/RiboUnmixModel/RiboUnmixModel.py",
        "Models/RiboUnmixModel/SharedProfileModel.py", "Models/RiboUnmixModel/DatasetBiasSubmodel.py",
        "analyses/audit_synthetic_capture_identifiability.py",
        "analyses/configs/synthetic_capture_identifiability_20261007.json",
    )]
    deviations = table(["Check", "Maximum absolute deviation"],
                       [[key, f"{value:.3g}"] for key, value in validation["maximum_deviations"].items()])
    content = TEMPLATE
    substitutions = {
        "RECOVERY": table(["Mechanism", "PCC(H,K)", "PCC(L,H): normalized product",
            "PCC(L,K): normalized product", "PCC(L,K): unnormalized product", "PCC(L,K): gamma=1"], recovery),
        "POOLING": table(["Mechanism", "PCC(A,K)", "PCC(H,K)", "RMSE(A,K)", "RMSE(H,K)"], pooling),
        "RESIDUAL": table(["Mechanism", "RMSE in log space: L vs H", "RMSE in log space: H vs K",
            "Median per-transcript error ratio", "Median common log-capture energy fraction"], residual),
        "DEVIATIONS": deviations,
        "CLIPPING": (f"{int(bounds.positions_checked.sum()):,} library-position values, "
            f"{int(bounds.positions_within_1e_6_of_bound.sum())} within 10⁻⁶ of the raw bound ±8; "
            f"maximum absolute saved raw score {bounds.max_abs_raw_log_gamma.max():.5f}"),
        "RSS": f"{memory.rss_gib.max():.3f}",
        "PARITY": f"{delta.max():.3g}",
        "SOURCES": "<ul>" + "".join(f"<li>{item}</li>" for item in source_links) + "</ul>",
        "OLD_REPORT": link(ROOT / "Docs/TODO/RiboUnmix_capture_pooling_analysis_20261002.html", "Earlier pooling audit"),
        "MASS_REPORT": link(audit.parent / "matched_mass_ablation_20261007/report/analysis_report.html", "Matched mass-conservation ablation"),
        "ARTIFACTS": " · ".join(link(path, path.name) for path in
            [audit / "manifest.json", metrics / "validation.json", metrics / "per_transcript.parquet",
             metrics / "profile_summary.csv", metrics / "oracle_summary.csv", metrics / "raw_score_bounds.csv",
             metrics / "log_error_identity.csv.gz", metrics / "memory_log.csv"]),
    }
    for key, value in substitutions.items():
        content = content.replace("@@" + key + "@@", value)
    if "@@" in content:
        raise ValueError("Unresolved report substitution")
    destination = audit / "analysis_report.html"
    if destination.exists() and not replace_report:
        raise FileExistsError(destination)
    destination.write_text(content)
    provenance = {
        "interpretation": "Read-only, single-seed, fixed-panel diagnosis; exact-fit constraints are not universal PCC ceilings.",
        "parity_max_absolute_error": float(delta.max()),
        "render_command": [sys.executable, *sys.argv],
        "inputs": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in [*paths, previous, Path(__file__)]},
        "report_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
    }
    (audit / "report_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(destination)
    print(f"48-arm compact-summary parity: max difference {delta.max():.3g}")


TEMPLATE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Why capture correction does not recover a cleaner K: model and data audit</title>
<style>
body{font:17px/1.6 system-ui,sans-serif;color:#202b35;background:#f4f6f8;margin:0}
main{max-width:1120px;margin:30px auto;padding:32px 42px;background:white;border-radius:10px}
h1{font-size:29px;line-height:1.25}h2{font-size:23px;margin-top:2em;color:#153e57}h3{font-size:19px}
a{color:#006f9b}code{font-size:.87em;overflow-wrap:anywhere}.table{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.45;margin:18px 0}
th,td{text-align:right;padding:10px 9px;border-bottom:1px solid #dde3e8}th{background:#edf3f6}
th:first-child,td:first-child{text-align:left}.callout{border-left:5px solid #0072b2;background:#edf6fc;padding:15px 20px}
.warning{border-color:#d55e00;background:#fff3ea}.small{font-size:14px;color:#52616c}.math{overflow-x:auto}
li{margin:.45em 0}@media(max-width:700px){main{margin:0;padding:18px}h1{font-size:25px}}
</style>
<script>window.MathJax={tex:{inlineMath:[['\\(','\\)']]}};</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
</head><body><main>
<h1>The learned shared profile is reference-relative, not automatically bias-free</h1>
<p class="small">Scientific diagnosis · 7 October 2026 · 48 completed fits · one fixed training seed · 1,920 held-out transcripts per fit</p>
<div class="callout"><strong>Main conclusion.</strong> The dominant high-depth discrepancy is a mismatch between the biological target and the shared reference fixed by the model. The trained model closely recovers that reference. Dataset-specific correction cannot remove a positional technical effect shared by all reference libraries under the current centering constraint. Removing product normalization does not remove this constraint.</div>
<p>This is an audit of <code>synthetic_capture_seed42_fixedalpha</code> and
<code>synthetic_capture_massfree_seed42_fixedalpha</code>, not an evaluation of every synthetic campaign. No simulation, count resampling, checkpoint loading, retraining, or model change was performed. New results use saved exports and deterministic reconstruction of saved capture coefficients.</p>

<h2>1. What these data actually contain</h2>
<p>These capture experiments start directly from the existing mean-one programmed kinetic profile \(K_t\).
They <strong>do not contain a TASEP trajectory layer</strong>. This differs from the older synthetic pipeline
\(K_t\to q_t^{(r)}\to Y_{t,d}^{(r)}\). For this campaign, suppressing the transcript index and writing
\(\langle v\rangle=n^{-1}\sum_i v_i\), the simulator uses</p>
<div class="math">\[
h_{d,i}=\frac{K_i c_{d,i}}{\langle K c_d\rangle},\qquad
Y_{d,r,i}\sim\operatorname{NB2}(C h_{d,i},\alpha=0.1),\quad r=1,2.
\]</div>
<p>Here \(c_d\in(0,1]^n\) is a physical capture probability; \(h_d\) is the library's expected mean-one shape.
Each library has the same nominal expected read budget. Two count replicas are drawn from that same library expectation;
random-number streams are addressed separately by library, depth, transcript and replica. The expectation and capture coefficients
are reused across depths \(C\in\{0.25,2,20\}\).</p>
<ul>
<li><strong>Fixed fragment ends:</strong> library-specific 5′- and 3′-end trinucleotide coefficients enter sigmoid retention probabilities.</li>
<li><strong>Variable boundaries:</strong> a library-specific mixture averages capture over ten 28–31-nt fragment windows.</li>
<li><strong>Length, GC and end interactions:</strong> retention adds length-dependent motifs, GC-polynomial terms and low-rank end interactions.</li>
<li><strong>Shared and protocol-family effects:</strong> an additional sequence-dependent retention factor is shared by all libraries, and a family factor is shared within each pair.</li>
</ul>
<p>\(A1,A2,B1,B2\) denote <strong>four libraries, not the two count replicas</strong>. Every fit already trains
all four jointly with distinct dataset IDs. The family labels A/B become operative in the fourth mechanism;
the other mechanisms still have separate library coefficients. The four mechanisms reuse parts of the coefficient construction,
so pooling their sixteen libraries does not produce sixteen independent technical mechanisms.</p>
<p>The source-aligned terminal entry is omitted; incomplete fragment windows retain a baseline capture probability and are not
cropped. Internal source codons are preserved. The matched experiment uses 15,364 training, 1,920 validation and 1,920 test transcripts,
with the same folds in both mass settings. Converted training-profile reliability weights are one; there is no quality-weighting intervention.</p>

<h2>2. What the model is constrained to represent</h2>
<p>The shared sequence branch predicts positive, mean-one \(L\). A sequence-and-dataset branch predicts raw log scores \(a_d\).
The fixed reference consists of the four active libraries with \(\pi_d=1/4\). On their common valid support, the implemented double centering is</p>
<div class="math">\[
g_{d,i}=a_{d,i}-\sum_e\pi_e a_{e,i}
-\left\langle a_d-\sum_e\pi_e a_e\right\rangle,\quad
\gamma_{d,i}=e^{g_{d,i}},\quad
\sum_d\pi_d g_{d,i}=0,\quad\langle g_d\rangle=0.
\]</div>
<p>For <code>mass_conservation=true</code>, the predicted library shape and counts are</p>
<div class="math">\[
s_{d,i}=\frac{L_i e^{g_{d,i}}}{\langle L e^{g_d}\rangle},\qquad
\widehat\mu_{d,r,i}=\langle Y_{d,r}\rangle s_{d,i}.
\]</div>
<p>For <code>false</code>, \(s_d=L e^{g_d}\) without that denominator. Count scale is the observed replica mean,
not an independently fitted transcript abundance. Training combines NB2 likelihood (coefficient 1), raw-count PCC loss (0.5)
and variance-stabilized PCC loss (0.5), with fixed dispersion 0.1. Correction dropout and the explicit gamma penalty are zero.
The fixed transcript-length reduction is unchanged between arms. Checkpoints are chosen by validation raw NB likelihood,
not test agreement with \(K\).</p>

<h2>3. Exact result: perfect library recovery determines H, not necessarily K</h2>
<p><strong>Hypotheses:</strong> positive profiles; identical support; fixed positive reference weights summing to one;
mean-one \(L\); cross-library log centering; and exact recovery \(s_d=h_d\) for the normalized product.
Taking logs and averaging across datasets gives</p>
<div class="math">\[
\sum_d\pi_d\log h_{d,i}
=\log L_i-\sum_d\pi_d\log\langle L e^{g_d}\rangle.
\]</div>
<p>The second term does not depend on position. Mean-one scaling therefore forces</p>
<div class="math">\[
L_i=H_i=\frac{\prod_d h_{d,i}^{\pi_d}}{\left\langle\prod_d h_d^{\pi_d}\right\rangle}
=\frac{K_i G_i}{\langle K G\rangle},\qquad G_i=\prod_d c_{d,i}^{\pi_d}.
\]</div>
<p>Thus <strong>\(H=K\) if and only if \(G\) is constant across positions</strong>. Neither independent count replicas,
greater read depth nor distinct library IDs ensures this. The realized capture coefficients were not constructed to make their
geometric average constant. Gaussian coefficients with mean zero in their sampling distribution are not the same as exactly
balanced realized log capture after a sigmoid and a fragment mixture.</p>
<p>Define the explicitly centered log shape \(\ell(v)=\log v-\langle\log v\rangle\). The compatible oracle correction is</p>
<div class="math">\[
g_d^\star=\ell(h_d)-\ell(H)=\ell(c_d)-\sum_e\pi_e\ell(c_e).
\]</div>
<p>Gamma can recover each library's <em>relative</em> capture effect. The shared technical component
\(\sum_e\pi_e\ell(c_e)\) is removed from gamma by construction and remains in the shared profile.
This conclusion follows already from cross-library centering; removing only the positional centering is not a cure.</p>
<div class="callout warning"><strong>Proof-audit verdict: correct only after a stated restriction.</strong>
Exact library reconstruction forces \(L=H\). It does not follow that every finite-data optimizer attains \(H\),
or that \(\operatorname{PCC}(H,K)\) is an absolute upper bound over all possible model outputs.</div>

<h2>4. The saved fits support target mismatch as the dominant high-depth issue</h2>
<p>All entries below are medians of 1,920 transcript-level PCCs at \(C=20\), not pooled codon correlations.
The gamma=1 column uses the normalized-product campaign. No held-out result was used to choose the checkpoint.</p>
@@RECOVERY@@
<p>The normalized-product model almost perfectly recovers \(H\) while retaining the discrepancy between \(H\) and \(K\).
This is strong evidence against a large failure to learn the imposed shared shape at high depth. It does not prove that every
network or optimizer limitation is absent, especially at low depth.</p>
<p>The next table compares errors after explicitly centering the logarithms. The ratio is computed per transcript before taking
the median; it is not a variance-explained statistic or a decomposition of PCC. The last column is
\(\|\sum_d\pi_d\ell(c_d)\|^2/\sum_d\pi_d\|\ell(c_d)\|^2\), where \(\|v\|^2=\langle v^2\rangle\).</p>
@@RESIDUAL@@
<p>Clipping audit: <strong>@@CLIPPING@@</strong>. Scope: the eight learned-gamma selected checkpoints at \(C=20\),
across both mass settings. This does not audit every training step. The reconstructed oracle correction also fits well inside the
raw-score bound. Therefore the amplitude clamp is not the leading explanation here; the centering constraint is.</p>

<h2>5. What mathematical bounds actually apply?</h2>
<h3>A conditional reconstruction–recovery trade-off</h3>
<p>For positive shapes and both centering constraints, a direct expansion yields</p>
<div class="math">\[
\sum_d\pi_d\|\ell(s_d)-\ell(h_d)\|^2
=\|\ell(L)-\ell(H)\|^2+
\sum_d\pi_d\|g_d-g_d^\star\|^2.
\]</div>
<p>To verify it, use \(\ell(s_d)=\ell(L)+g_d\) and \(\ell(h_d)=\ell(H)+g_d^\star\).
The cross term vanishes because the weighted dataset mean of \(g_d-g_d^\star\) is zero.
This identity holds for both product choices on the centered-log shape scale; it is <strong>not an identity for NB loss or raw-scale RMSE</strong>.</p>
<p>If the left-hand side is at most \(\varepsilon^2\), the triangle inequality gives</p>
<div class="math">\[
\|\ell(L)-\ell(K)\|\ge
\max\{0,\|\ell(H)-\ell(K)\|-\varepsilon\}.
\]</div>
<p>This is a genuine conditional error floor: a very accurate library fit cannot simultaneously have an arbitrarily accurate
biological profile when the gauge-imposed reference is wrong. At fixed \(L=K\), the smallest centered-log library error over
admissible correction functions is \(\|\ell(H)-\ell(K)\|\), achieved by \(g^\star\) when the correction function class can realize it.</p>
<h3>A conditional Pearson bound, not a universal ceiling</h3>
<p>For nonconstant \(L,H,K\), put \(r=\operatorname{PCC}(L,H)\) and \(c=\operatorname{PCC}(H,K)\).
Decomposing the centered unit profiles into components parallel and orthogonal to \(H\), then bounding the orthogonal inner
product, gives</p>
<div class="math">\[
rc-\sqrt{(1-r^2)(1-c^2)}\le\operatorname{PCC}(L,K)
\le rc+\sqrt{(1-r^2)(1-c^2)}.
\]</div>
<p>As \(r\to1\), both bounds converge to \(c\). But \(r\) is not fixed by the output architecture alone.
For example, \(L=K,\gamma=1\) satisfies its output constraints and has PCC 1 with \(K\), at the cost of an inaccurate
library fit. A tested positive three-position, two-library counterexample has PCC\((H,K)=-0.03037\),
yet the admissible choice \(L=K\) has PCC 1. Bounds were checked per transcript, never by substituting cohort medians.</p>
<h3>A broader identifiability obstruction</h3>
<p>Without additional information about biology or capture, positive \(a\) gives an observationally equivalent factorization</p>
<div class="math">\[
K'=\frac{Ka}{\langle Ka\rangle},\qquad c'_d=\kappa_d c_d/a,\qquad
\frac{K'c'_d}{\langle K'c'_d\rangle}=h_d,
\]</div>
<p>where positive library constants \(\kappa_d\) can keep all capture probabilities at most one. The expected profiles and
their NB2 count distributions are unchanged. If \(a\) is sequence-dependent, merely giving sequence to both networks does not
resolve the ambiguity. This proves nonidentifiability for the broad multiplicative model class, <strong>not</strong> impossibility
for a method supplied with a calibrated capture law, an unbiased reference, or independently justified biological restrictions.</p>
<h3>Count-sampling noise is a different limitation</h3>
<p>For two independently sampled NB2 replicas with the same expected shape, the exact conditional variance is</p>
<div class="math">\[
\operatorname{Var}\!\left(\frac{Y_{d,1,i}+Y_{d,2,i}}{2C}\,\middle|\,h_{d,i}\right)
=\frac{h_{d,i}}{2C}+\frac{\alpha h_{d,i}^2}{2}.
\]</div>
<p>Greater depth reduces the first term, but with fixed overdispersion and only two replicas the second remains.
This limits the precision of an individual sampled count average. It is not a universal ceiling on recovering deterministic
sequence-derived \(K\): a sequence model can borrow information across transcripts, and the capture-reference mismatch above
already exists before any counts are sampled. Replicate agreement must not be presented as a learned model's performance ceiling.</p>

<h2>6. Why the arithmetic mean can beat learned gamma here</h2>
<p>With gamma fixed to one, every library receives the same predicted shape. For an unconstrained common mean, equal scales,
equal weights and fixed-dispersion NB likelihood alone, the first-order condition gives the arithmetic mean of observations:
\(\partial_\mu\mathrm{NLL}(y;\mu)=(\mu-y)/[\mu(1+\alpha\mu)]\).
The actual sequence network, observed replica scales, mean-one constraint and added correlation losses mean it is not forced
to reproduce each transcript's noisy arithmetic mean exactly; it can also denoise through shared sequence features.</p>
<p>Nevertheless, the noiseless arithmetic reference \(A=D^{-1}\sum_d h_d\) is closer to \(K\) than \(H\) by the cohort medians
in all four mechanisms:</p>
@@POOLING@@
<p>@@OLD_REPORT@@ already noted this distinction. Showing that arithmetic pooling leaves bias does <strong>not</strong>
show that this particular geometric-reference model removes more bias. For these fixed coefficients the latter premise is false.
Learning gamma improves library-specific reconstruction while moving the shared profile toward a different, sometimes less biological reference.</p>

<h2>7. Why turning mass conservation off does not solve it</h2>
<p>Cross-library centering remains active. Moreover, since \(\sum_d\pi_d g_{d,i}=0\),</p>
<div class="math">\[
\sum_d\pi_d e^{g_{d,i}}\ge1,
\qquad \sum_d\pi_d\langle L e^{g_d}\rangle\ge\langle L\rangle=1.
\]</div>
<p>With strictly positive \(L\) and a nonzero correction, the second inequality is strict. Thus the unnormalized product cannot
exactly reproduce four distinct mean-one library expectations while retaining this gauge and the fixed observed-count scale.
It introduces a conflict between total mass and shape instead of making the biological component identifiable.
@@MASS_REPORT@@ shows worse library-shape RMSE and raw count likelihood for learned gamma without product normalization
in all twelve mechanism–depth comparisons. At high depth, agreement with \(K\) is also lower in every mechanism.</p>

<h2>8. What would resolve the research question?</h2>
<ol>
<li><strong>First separate correct reference choice from correction capacity.</strong> Use the already saved unbiased control
as an explicitly fixed reference, and include the same control data in the learned-gamma and gamma=1 training arms.
The reference weights must anchor to that control, not equally average it with the biased libraries: otherwise residual bias remains in \(H\).
This is an anchored positive control, not a claim that such a reference exists in real data. A third arm using the same five libraries
with equal-reference weighting isolates the reference choice. Keep folds, losses, initialization and count data matched.</li>
<li><strong>Use a prespecified favorable identifiability control.</strong> In a separate authorized generation experiment,
construct capture effects with position-constant geometric product but a distorted arithmetic average. Then the reference target really is
\(K\), and comparison against gamma=1 directly tests whether the correction can exploit that structure. Do not select the control after seeing test-model performance.</li>
<li><strong>Retain the present experiment as a deliberate limitation test.</strong> Its shared and family capture effects expose
what the chosen constraint cannot remove. Report recovery of the reference-relative profile and relative correction separately from recovery of \(K\).</li>
<li><strong>Do not expect more depth alone to change the reference.</strong> Repeating identical capture effects at new depths
reduces noise but leaves \(H\) unchanged for balanced reference weights. More genuinely diverse libraries can reduce finite-panel residuals
only under assumptions about their mean log capture; a shared effect remains. Relaxing the clamp or dropping centering alone is not a demonstrated solution.</li>
</ol>
<p><strong>Defensible conclusion:</strong> these data support accurate recovery of a reference-relative shared shape and library-specific
departures. They do not support the stronger claim that the present constraint universally extracts a cleaner biological profile than a shared predictor
with gamma fixed to one. An advantage in biological disentanglement needs an identifiable experimental target or external calibration.</p>

<h2>9. Checks, scope and reproducibility</h2>
<p>New computation: 92,160 compact scalar rows, 7,680 transcript–mechanism oracle rows, and 15,360 independent saved-export
checks of the log-error identity. No undefined PCC was observed. Deterministic generator reconstruction matches the saved expected shapes exactly.
Maximum sampled resident memory: @@RSS@@ GiB. No position-level arrays were pooled across transcripts; a temporary disk-backed index handled library-order lookup.</p>
@@DEVIATIONS@@
<p>Tolerances: 2×10⁻¹² for float64 algebraic identities; 3×10⁻⁶ for the independently saved prediction identity;
10⁻¹⁰ for per-transcript Pearson bounds and cross-report median parity; 10⁻¹⁴ for the toy checks.
Maximum discrepancy against the earlier 48-fit matched-summary metrics: @@PARITY@@.
The previous matched audit also verified runtime configurations, support, mean-one scaling, decoder reconstruction and unchanged folds.</p>
<p>The successful bounded run is the directory ending <code>_v2</code>. The first attempt stopped before scoring due to an SQLite
case-insensitive column-name collision; it is not evidence. The repaired run passed all assertions and manifest validation.
One training seed and fixed capture coefficients limit generalization; the exact algebra does not depend on the empirical seed.</p>
<p><strong>Review classification:</strong> computation audit plus self-review of the proof and mathematical prose, not independent peer review.
The conditional claims, limiting cases and counterexample were checked. Numerical evidence does not establish a universal statement about all capture mechanisms.</p>
<p>@@ARTIFACTS@@</p>
<p>The bounded-run manifest contains the exact command, input/output hashes and software information. The report renderer is
<code>analyses/report_synthetic_capture_identifiability.py --audit-dir AUDIT_DIRECTORY</code> (run with the project Python interpreter).
Rendering refuses to overwrite a report unless <code>--replace-report</code> is supplied; scalar metrics are never modified.
MathJax requires internet access; all text and tables remain available without it.</p>
<h3>Implementation sources inspected</h3>@@SOURCES@@
</main></body></html>'''


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--replace-report", action="store_true")
    args = parser.parse_args()
    render(args.audit_dir.resolve(), args.replace_report)
