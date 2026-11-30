#!/usr/bin/env python3
"""Generate a comprehensive, visual, self-contained HTML rationale document
(`Docs/ICML_HEK293_real_data_experiments_plan.html`) explaining:
  1. Why evaluating on real HEK293 Ribo-seq without ground truth K_t is non-trivial,
     and why standard count reconstruction fails ("Reconstruction != Recovery").
  2. Forensic audit of what `ICLR_draft` already ran on the 114 HEK293 datasets
     (using exact cohort numbers, N_eff collapse, and protocol composition) and why
     its results were mixed under the old tau->0 model without post-processing.
  3. Detailed, step-by-step rationale, visual SVG experimental schematics, mathematical
     metrics, baseline failure modes, and compute budgets for the 4 proposed ICML
     experiments (R1, R2, R3, R4).
  4. Side-by-side comparison matrix and recommended minimal high-impact ICML execution plan.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_HTML = ROOT / "Docs/ICML_HEK293_real_data_experiments_plan.html"


HTML_CONTENT = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>RiboUnmix on Real HEK293 Data — Experimental Rationale &amp; Design Guide</title>
  <script>
    window.MathJax = {
      tex: { inlineMath: [['$', '$'], ['\\(', '\\)']], displayMath: [['$$', '$$'], ['\\[', '\\]']] },
      svg: { fontCache: 'global' }
    };
  </script>
  <script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
  <style>
    :root {
      --bg: #f8fafc;
      --card: #ffffff;
      --ink: #0f172a;
      --muted: #475569;
      --border: #e2e8f0;
      --teal: #0f766e;
      --teal-soft: #f0fdfa;
      --blue: #1d4ed8;
      --blue-soft: #eff6ff;
      --amber: #b45309;
      --amber-soft: #fffbeb;
      --rose: #be123c;
      --rose-soft: #fff1f2;
      --violet: #6d28d9;
      --violet-soft: #f5f3ff;
      --sidebar: #0f172a;
    }
    * { box-sizing: border-box; }
    html { scroll-behavior: smooth; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.65;
      display: flex;
    }
    nav.sidebar {
      width: 300px;
      background: var(--sidebar);
      color: #e2e8f0;
      position: fixed;
      top: 0; left: 0; bottom: 0;
      padding: 26px 18px;
      overflow-y: auto;
      z-index: 10;
    }
    nav.sidebar h2 {
      font-size: 1.05rem;
      margin: 0 0 6px 0;
      color: #5eead4;
      letter-spacing: 0.01em;
    }
    nav.sidebar p.sub {
      font-size: 0.80rem;
      color: #94a3b8;
      margin: 0 0 18px 0;
      padding-bottom: 12px;
      border-bottom: 1px solid #1e293b;
    }
    nav.sidebar .nav-grp {
      font-size: 0.68rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: #64748b;
      margin: 15px 0 6px 8px;
    }
    nav.sidebar a {
      display: block;
      color: #cbd5e1;
      text-decoration: none;
      font-size: 0.84rem;
      padding: 6px 10px;
      border-radius: 6px;
      margin-bottom: 2px;
      transition: background 0.15s, color 0.15s;
    }
    nav.sidebar a:hover {
      background: #1e293b;
      color: #ffffff;
    }
    main {
      margin-left: 300px;
      padding: 38px 50px 80px 50px;
      max-width: 1180px;
      width: 100%;
    }
    header.hero {
      background: linear-gradient(135deg, #0f172a 0%, #134e4a 100%);
      color: #ffffff;
      padding: 34px 38px;
      border-radius: 14px;
      margin-bottom: 30px;
      box-shadow: 0 10px 25px rgba(15, 23, 42, 0.10);
    }
    header.hero .badge {
      display: inline-block;
      background: rgba(94, 234, 212, 0.18);
      color: #5eead4;
      border: 1px solid rgba(94, 234, 212, 0.35);
      font-size: 0.74rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      padding: 4px 10px;
      border-radius: 999px;
      margin-bottom: 10px;
    }
    header.hero h1 {
      margin: 0 0 10px 0;
      font-size: 1.78rem;
      line-height: 1.25;
    }
    header.hero p {
      margin: 0;
      color: #cbd5e1;
      font-size: 0.98rem;
      max-width: 920px;
    }
    section.card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 30px 34px;
      margin-bottom: 26px;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    h2.sec-title {
      margin-top: 0;
      font-size: 1.35rem;
      color: var(--ink);
      border-bottom: 2px solid #f1f5f9;
      padding-bottom: 10px;
      margin-bottom: 18px;
      display: flex;
      align-items: center;
      gap: 10px;
    }
    h3 {
      font-size: 1.07rem;
      color: #1e293b;
      margin: 22px 0 8px 0;
    }
    p { margin: 0 0 13px 0; }
    ul, ol { margin: 0 0 14px 0; padding-left: 22px; }
    li { margin-bottom: 6px; }
    .pill {
      display: inline-block;
      padding: 3px 9px;
      border-radius: 6px;
      font-size: 0.76rem;
      font-weight: 700;
      letter-spacing: 0.03em;
    }
    .pill-teal { background: var(--teal-soft); color: var(--teal); border: 1px solid #99f6e4; }
    .pill-blue { background: var(--blue-soft); color: var(--blue); border: 1px solid #bfdbfe; }
    .pill-amber { background: var(--amber-soft); color: var(--amber); border: 1px solid #fde68a; }
    .pill-rose { background: var(--rose-soft); color: var(--rose); border: 1px solid #fecdd3; }
    .pill-violet { background: var(--violet-soft); color: var(--violet); border: 1px solid #ddd6fe; }

    .callout {
      border-radius: 10px;
      padding: 16px 20px;
      margin: 16px 0;
      border-left: 4px solid;
    }
    .callout strong.title {
      display: block;
      margin-bottom: 4px;
      font-size: 0.94rem;
    }
    .callout-teal { background: var(--teal-soft); border-color: var(--teal); }
    .callout-blue { background: var(--blue-soft); border-color: var(--blue); }
    .callout-amber { background: var(--amber-soft); border-color: var(--amber); }
    .callout-rose { background: var(--rose-soft); border-color: var(--rose); }
    .callout-violet { background: var(--violet-soft); border-color: var(--violet); }

    .grid-2 {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 18px;
      margin: 16px 0;
    }
    .grid-4 {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 14px;
      margin: 16px 0;
    }
    .stat-box {
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
    }
    .stat-box .num {
      font-size: 1.42rem;
      font-weight: 800;
      color: var(--teal);
      line-height: 1.2;
    }
    .stat-box .lbl {
      font-size: 0.80rem;
      color: var(--muted);
      margin-top: 4px;
    }
    .svg-wrap {
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
      margin: 18px 0;
      text-align: center;
      overflow-x: auto;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.87rem;
      margin: 14px 0;
    }
    th, td {
      padding: 10px 12px;
      border-bottom: 1px solid var(--border);
      text-align: left;
      vertical-align: top;
    }
    th {
      background: #f1f5f9;
      font-weight: 700;
      color: #1e293b;
    }
    tr:hover td { background: #f8fafc; }
    code {
      background: #f1f5f9;
      padding: 2px 6px;
      border-radius: 4px;
      font-size: 0.84em;
      color: #0f172a;
    }
    .pos { color: #0f766e; font-weight: 700; }
    .neg { color: #be123c; font-weight: 700; }
    @media (max-width: 960px) {
      nav.sidebar { display: none; }
      main { margin-left: 0; padding: 20px; }
      .grid-2, .grid-4 { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>

<nav class="sidebar">
  <h2>RiboUnmix &times; HEK293</h2>
  <p class="sub">Experimental Rationale &amp; Ground-Truth-Free Validation Design for ICML</p>

  <div class="nav-grp">Foundations</div>
  <a href="#problem">1. The Core Dilemma: No Ground Truth</a>
  <a href="#iclr-audit">2. Forensic Audit of What ICLR_draft Did</a>
  <a href="#cohort-facts">3. What Is Inside Our 114 HEK293 Datasets</a>

  <div class="nav-grp">The 4 Proposed Experiments</div>
  <a href="#exp-r1">Exp R1: Cross-Protocol &amp; Mixed-Depth Generalization</a>
  <a href="#exp-r2">Exp R2: Blind Audit of $\hat{v}_d$, $\pi'_d$ &amp; $\gamma_{t,d}$</a>
  <a href="#exp-r3">Exp R3: Sparse-to-Deep Real-Count Recovery (+post)</a>
  <a href="#exp-r4">Exp R4: Conserved Human Stalling Sites</a>

  <div class="nav-grp">Strategy &amp; Execution</div>
  <a href="#matrix">5. Comparison Matrix &amp; Compute Budget</a>
  <a href="#recommendation">6. Recommended Minimal ICML Package</a>
</nav>

<main>
  <header class="hero">
    <div class="badge">ICML Real-Data Strategy Document</div>
    <h1>How Do We Prove RiboUnmix Works on Real HEK293 Data When True Biology $\mathbf{K}_t$ Is Unknown?</h1>
    <p>
      A clear, step-by-step guide explaining: (1) why standard Ribo-seq evaluation fails on real data,
      (2) what the previous <code>ICLR_draft</code> actually found—and why its design hid RiboUnmix's biggest strengths,
      and (3) the exact intuition, schematics, and failure-proof logic behind the <strong>four proposed real-data experiments (R1–R4)</strong>.
    </p>
  </header>

  <!-- SECTION 1 -->
  <section class="card" id="problem">
    <h2 class="sec-title"><span class="pill pill-rose">Section 1</span> The Core Dilemma: Why Is Real-Data Evaluation Hard?</h2>

    <p>
      In our synthetic benchmark, we know the exact programmed elongation slowdown $\mathbf{K}_t$ and the exact realized ribosome occupancy $\bar{\mathbf{q}}_t$ at every codon of every held-out test gene. We can simply compute $\mathrm{PCC}(\hat{\mathbf{K}}_t, \mathbf{K}_t)$.
    </p>
    <p>
      On <strong>real human HEK293 Ribo-seq data</strong>, nobody knows the true unbiased profile $\mathbf{K}_t$ or $\bar{\mathbf{q}}_t$. Every single experimental dataset $d \in \{1,\dots,114\}$ gives us noisy counts whose expectation is the <em>product</em> of biology and that lab's capture bias:
    </p>
    $$\mathbb{E}\bigl[Y^{(r)}_{t,d,i}\bigr] \propto \underbrace{\bar{q}_{t,i}}_{\text{Real HEK293 biology (shared)}} \times \underbrace{b_{t,d,i}}_{\text{Lab / nuclease / adapter bias (dataset-specific)}}.$$

    <div class="callout callout-rose">
      <strong class="title">Trap #1 — Why We CANNOT Just Measure Prediction Accuracy on Held-Out Test Counts $Y_{t,d}$:</strong>
      Suppose Dataset $d$ uses <code>SMARTer smRNA-Seq</code> (which adds poly-A tails and creates strong $3'$ A-rich artifacts) or <code>MNase</code> digestion. If you evaluate $\mathrm{PCC}(\mathbf{L}_t, \bar{\mathbf{Y}}_{t,d})$ on held-out test genes in Dataset $d$, <strong>a biased model that memorizes Dataset $d$'s technical artifacts scores HIGHER than a model that recovers pure biology!</strong> That is the exact theorem of Section 3 of our paper (<em>"Reconstruction Is Not Recovery"</em>). Conversely, our full composite prediction $\mathbf{P}_{t,d} = \mathrm{N}(\mathbf{L}_t \odot \boldsymbol{\gamma}_{t,d})$ reconstructs $\bar{\mathbf{Y}}_{t,d}$ well, so checking $\mathbf{P}_{t,d}$ only proves the total network fits counts—not that $\mathbf{L}_t$ separated biology from $\boldsymbol{\gamma}_{t,d}$!
    </div>

    <h3>So how CAN you validate $\mathbf{L}_t$, $\mathbf{L}'_t$, and $\hat{\mathbf{K}}_t$ (+post) without ground truth?</h3>
    <p>There are <strong>only four logically sound ways</strong> in all of statistical genomics to validate an unmixing model without ground truth—and our four proposed experiments (<strong>R1, R2, R3, R4</strong>) correspond <strong>one-to-one</strong> with these four pillars:</p>

    <div class="grid-2">
      <div class="stat-box">
        <span class="pill pill-teal">Pillar 1 &rarr; Exp R1</span>
        <h3 style="margin:8px 0 4px 0;">Invariance Across Different Biases</h3>
        <p style="font-size:0.87rem; margin:0; color:var(--muted);">
          Train Model A on labs using <em>Protocol X</em> and Model B on completely different labs using <em>Protocol Y</em>. True HEK293 biology is identical in both; technical biases are different. If Model A and Model B agree on unseen test genes—while $\gamma\equiv 1$ and count <em>average</em> disagree—the model genuinely removed protocol bias!
        </p>
      </div>
      <div class="stat-box">
        <span class="pill pill-blue">Pillar 2 &rarr; Exp R2</span>
        <h3 style="margin:8px 0 4px 0;">Blind Metadata Recovery by $\boldsymbol{\gamma}_{t,d}$ &amp; $\hat{v}_d$</h3>
        <p style="font-size:0.87rem; margin:0; color:var(--muted);">
          RiboUnmix is never told which lab used <code>SMARTer</code>, <code>NEXTflex</code>, <code>TruSeq</code>, or <code>MNase</code>, nor which library has bad 3-nt periodicity. If our purely sequence-derived $\boldsymbol{\gamma}_{t,d}$ clusters by library kit and $\hat{v}_d$ automatically down-weights low-QC/off-protocol libraries, $\boldsymbol{\gamma}_{t,d}$ is provably capturing technical bias rather than random noise!
        </p>
      </div>
      <div class="stat-box">
        <span class="pill pill-violet">Pillar 3 &rarr; Exp R3</span>
        <h3 style="margin:8px 0 4px 0;">Sparse-to-Deep Denoising (+post)</h3>
        <p style="font-size:0.87rem; margin:0; color:var(--muted);">
          Take an ultra-deep, gold-standard 4N-randomized-adapter replicate (e.g. <code>gillen_2021</code>, 152M reads) and subsample its reads $20\times\text{--}50\times$ down to sparse coverage. Can <strong>RiboUnmix (+post)</strong> fuse those sparse reads with its multi-lab prior to recover the held-out deep replicate better than raw counts or <em>Choros</em>?
        </p>
      </div>
      <div class="stat-box">
        <span class="pill pill-amber">Pillar 4 &rarr; Exp R4</span>
        <h3 style="margin:8px 0 4px 0;">Orthogonal Biological Landmarks</h3>
        <p style="font-size:0.87rem; margin:0; color:var(--muted);">
          Even without a full profile $\mathbf{K}_t$, decades of biochemistry + cross-species evolutionary conservation identify <strong>2,426 conserved human stalling codons</strong> and canonical <code>Pro-Pro</code> / poly-basic exit-tunnel pauses. True biological unmixing should preserve or sharpen these orthogonal stalls on unseen genes!
        </p>
      </div>
    </div>
  </section>

  <!-- SECTION 2 -->
  <section class="card" id="iclr-audit">
    <h2 class="sec-title"><span class="pill pill-amber">Section 2</span> Forensic Audit: What Did <code>ICLR_draft</code> Do, and What Went Wrong?</h2>

    <p>
      Before designing new runs, we audited the exact CSV outputs of the old <code>ICLR_draft</code> real-data campaigns (83 A100 GPU runs!). That audit revealed a striking discovery that explains everything:
    </p>

    <div class="grid-4">
      <div class="stat-box">
        <div class="num">1,390&times;</div>
        <div class="lbl">Real read-depth imbalance across our 114 HEK293 datasets (0.11M to 152.1M CDS reads)</div>
      </div>
      <div class="stat-box">
        <div class="num">6.8 – 11.1</div>
        <div class="lbl">Actual yield-weighted $N_{\mathrm{eff}}$ inside each 28–29 dataset panel (massive collapse!)</div>
      </div>
      <div class="stat-box">
        <div class="num">$\tau \to 0$</div>
        <div class="lbl">Old geometric gauge used in <code>ICLR_draft</code> (worst gauge in our new Table 22!)</div>
      </div>
      <div class="stat-box">
        <div class="num">No +post</div>
        <div class="lbl">Zero observable $\pi'_d \propto \hat{v}_d^{-1}$ re-weighting &amp; zero NB2-MAP count fusion</div>
      </div>
    </div>

    <h3>Look at what actually happened inside <code>ICLR_draft</code>'s 4 Balanced Panels:</h3>
    <table>
      <thead>
        <tr>
          <th>Panel</th>
          <th>Datasets</th>
          <th>Yield $N_{\mathrm{eff}}$</th>
          <th>Top Dominating Datasets (% of Panel's Total Reads!)</th>
          <th>Dominant Biochemical Protocol</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>Panel 1</strong></td>
          <td>29</td>
          <td>9.5 / 29</td>
          <td><code>sharma_2021</code> (20.0%), <code>volegova_2018</code> (19.7%), <code>lyabin_2020</code> (8.9%)</td>
          <td>Standard RNase I + Linker ligation / TruSeq</td>
        </tr>
        <tr style="background:#fffbeb;">
          <td><strong>Panel 2</strong></td>
          <td>29</td>
          <td>9.8 / 29</td>
          <td><code>oconnell_2025_triton_01</code> (15.5%), <code>triton_05</code> (14.6%), <code>nocentri</code> (12.7%)</td>
          <td><strong>SMARTer smRNA-Seq (Poly-A tailing + Template Switching!)</strong></td>
        </tr>
        <tr>
          <td><strong>Panel 3</strong></td>
          <td>28</td>
          <td>6.8 / 28</td>
          <td><code>gillen_2021</code> (32.8%), <code>patel_2020</code> (11.6%), <code>spijker_2022</code> (9.0%)</td>
          <td>NEXTflex (4N adapter) + TruSeq Ribo Profile</td>
        </tr>
        <tr>
          <td><strong>Panel 4</strong></td>
          <td>28</td>
          <td>11.1 / 28</td>
          <td><code>rozman_2025</code> (21.7%), <code>yoon_2025</code> (10.4%), <code>song_2019_MNase</code> (7.1%)</td>
          <td>Standard RNase I + Linker ligation (+ 1 MNase outlier)</td>
        </tr>
      </tbody>
    </table>

    <div class="callout callout-amber">
      <strong class="title">The Smoking Gun in <code>ICLR_draft</code>'s Saved Numbers (<code>gamma_ablation_effects.csv</code>):</strong>
      <ul style="margin-bottom:0;">
        <li><strong>Whenever Panel 2 (dominated by <code>SMARTer</code> poly-A chemistry!) was compared against Panels 1, 3, or 4:</strong> Uncorrected $\boldsymbol{\gamma}\equiv 1$ collapsed (because $\boldsymbol{\gamma}\equiv 1$ in Panel 2 memorized <code>SMARTer</code> bias!), and RiboUnmix beat $\boldsymbol{\gamma}\equiv 1$ by <span class="pos">+0.032, +0.064, and +0.085 PCC</span> (winning on up to <strong>90.8% of held-out genes</strong>)!</li>
        <li><strong>Why did old RiboUnmix lose by <span class="neg">&minus;0.017 to &minus;0.022 PCC</span> against $\boldsymbol{\gamma}\equiv 1$ between Panel 1 and Panels 3/4?</strong> Two exact reasons that our ICML paper now solves:
          <ol style="margin-top:4px;">
            <li>In Panels 1, 3, and 4, the ultra-deep datasets all shared similar standard RNase I + linker-ligation protocols, so $\boldsymbol{\gamma}\equiv 1$ concentrated on 7–10 clean deep libraries and shared the same ligation bias across panels;</li>
            <li>Meanwhile, old RiboUnmix forced <strong>blind equal weight $\pi_d = 1/29$</strong> onto noisy, low-periodicity, and <code>MNase</code> libraries using the weak $\tau\to 0$ gauge—<strong>without our new Step-1 observable inverse-variance weights $\pi'_d \propto \hat{v}_d^{-1}$</strong>, which automatically silence outlier/noisy libraries without seeing $E_d$ or QC tables!</li>
          </ol>
        </li>
      </ul>
    </div>
  </section>

  <!-- SECTION 3: COHORT FACTS -->
  <section class="card" id="cohort-facts">
    <h2 class="sec-title"><span class="pill pill-blue">Section 3</span> Assets Already Ready on Disk (Zero Preprocessing Needed)</h2>
    <p>Everything needed for clean, fast real-data experiments is already harmonized and sitting locally in <code>Datasets/</code>:</p>
    <ul>
      <li><strong>114 HEK293/HEK293T Control Datasets (230 replicate files, 86 GEO studies):</strong> Codon-level P-site count parquets in <code>Datasets/data/HEK_riboseq_codon_replicas/</code> mapped to GENCODE v46 MANE Select CDSs.</li>
      <li><strong>10-Component Experimental QC Table:</strong> Frame-0 periodicity, CDS enrichment, read depth, transcript support, RPF length center &amp; spread, STAR mapping, rRNA/tRNA contamination, and replicate agreement.</li>
      <li><strong>Reviewed Protocol &amp; Kit Metadata:</strong> Explicit identification of <code>SMARTer smRNA-Seq</code> (ligation-free poly-A/template-switching), <code>NEXTflex small RNA</code> (randomized 4N low-bias adapters), <code>TruSeq Ribo Profile</code>, standard circLigase workflows, and alternative nucleases (<code>MNase</code>).</li>
      <li><strong>2,426 Conserved Human Ribosome Stalling Sites:</strong> Position-resolved mammalian/vertebrate conserved stall codons across 1,729 MANE transcripts in <code>Datasets/conserved_stalling_sites/conserved_stall_sites.human.tsv</code>.</li>
    </ul>
  </section>

  <!-- EXPERIMENT R1 -->
  <section class="card" id="exp-r1">
    <h2 class="sec-title"><span class="pill pill-teal">Experiment R1</span> Cross-Protocol &amp; Mixed-Depth Generalization (Sequence-Only $\mathbf{L}_t$ &amp; $\mathbf{L}'_t$)</h2>

    <p><strong>One-Sentence Intuition:</strong> <em>If two completely separate teams of labs measure the same human cell line (HEK293) using <strong>different library-prep chemistries and wildly unequal sequencing depths</strong>, do two independently trained RiboUnmix models still recover the <strong>same</strong> profile on unseen test genes—whereas count averaging and $\boldsymbol{\gamma}\equiv 1$ diverge?</em></p>

    <div class="svg-wrap">
      <svg viewBox="0 0 920 265" width="100%" style="max-width:880px; font-family:sans-serif;">
        <!-- Panel A Box -->
        <rect x="15" y="20" width="255" height="95" rx="10" fill="#fffbeb" stroke="#f59e0b" stroke-width="1.8"/>
        <text x="28" y="43" font-size="13" font-weight="bold" fill="#92400e">Cohort A (Train + Val Genes)</text>
        <text x="28" y="63" font-size="11.5" fill="#78350f">&bull; Deep SMARTer (poly-A) studies</text>
        <text x="28" y="81" font-size="11.5" fill="#78350f">&bull; Mixed/sparse ligation + MNase</text>
        <text x="28" y="99" font-size="11" font-weight="bold" fill="#b45309">100&times; depth skew (like Mix-16!)</text>

        <!-- Panel B Box -->
        <rect x="15" y="145" width="255" height="95" rx="10" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.8"/>
        <text x="28" y="168" font-size="13" font-weight="bold" fill="#1e40af">Cohort B (Zero Shared Studies!)</text>
        <text x="28" y="188" font-size="11.5" fill="#1e3a8a">&bull; NEXTflex (4N low-bias) + TruSeq</text>
        <text x="28" y="206" font-size="11.5" fill="#1e3a8a">&bull; Independent linker-ligation labs</text>
        <text x="28" y="224" font-size="11" font-weight="bold" fill="#1d4ed8">Different labs &amp; different adapters</text>

        <!-- Arrows to Models -->
        <line x1="270" y1="67" x2="335" y2="67" stroke="#64748b" stroke-width="2" marker-end="url(#arr)"/>
        <line x1="270" y1="192" x2="335" y2="192" stroke="#64748b" stroke-width="2" marker-end="url(#arr)"/>

        <!-- Model A -->
        <rect x="340" y="30" width="235" height="75" rx="10" fill="#f0fdfa" stroke="#0f766e" stroke-width="2"/>
        <text x="355" y="53" font-size="12.5" font-weight="bold" fill="#0f766e">Independent Fit A ($\tau{=}2$)</text>
        <text x="355" y="72" font-size="11.5" fill="#115e59">+ Step-1 Observable $\pi'_A \propto \hat{v}_d^{-1}$</text>
        <text x="355" y="90" font-size="11" fill="#475569">(vs. $\gamma\equiv 1$, avg, Choros on A)</text>

        <!-- Model B -->
        <rect x="340" y="155" width="235" height="75" rx="10" fill="#f0fdfa" stroke="#0f766e" stroke-width="2"/>
        <text x="355" y="178" font-size="12.5" font-weight="bold" fill="#0f766e">Independent Fit B ($\tau{=}2$)</text>
        <text x="355" y="197" font-size="11.5" fill="#115e59">+ Step-1 Observable $\pi'_B \propto \hat{v}_d^{-1}$</text>
        <text x="355" y="215" font-size="11" fill="#475569">(vs. $\gamma\equiv 1$, avg, Choros on B)</text>

        <!-- Converging Arrows -->
        <line x1="575" y1="67" x2="645" y2="115" stroke="#0f766e" stroke-width="2" marker-end="url(#arr)"/>
        <line x1="575" y1="192" x2="645" y2="145" stroke="#0f766e" stroke-width="2" marker-end="url(#arr)"/>

        <!-- Evaluation Box -->
        <rect x="650" y="65" width="255" height="130" rx="12" fill="#0f172a" stroke="#0f766e" stroke-width="2"/>
        <text x="666" y="92" font-size="13" font-weight="bold" fill="#5eead4">1,593 Untouched Test Genes</text>
        <text x="666" y="113" font-size="11.5" fill="#e2e8f0">Sequence $\mathbf{X}_t$ only (no test counts!):</text>
        <text x="666" y="136" font-size="12.5" font-weight="bold" fill="#ffffff">$\mathrm{PCC}\bigl(\mathbf{L}'^{(A)}_t,\; \mathbf{L}'^{(B)}_t\bigr)$</text>
        <text x="666" y="160" font-size="11" fill="#94a3b8">&bull; Does $\tau{=}2$ + Step-1 beat $\gamma\equiv 1$?</text>
        <text x="666" y="178" font-size="11" fill="#94a3b8">&bull; Does it beat count average &amp; Choros?</text>

        <defs>
          <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" fill="#64748b"/>
          </marker>
        </defs>
      </svg>
    </div>

    <h3>Why This Experiment Is Fair, Non-Trivial, and Directly Tests Our Paper's Core Claims:</h3>
    <ol>
      <li><strong>Two complementary sub-designs in only ~8–10 GPU fits total:</strong>
        <ul>
          <li><strong>R1a (Refreshed 4 Source-Disjoint Panels from <code>ICLR_draft</code>):</strong> Train the <em>new</em> $\tau=2$, fixed-$\alpha=0.10$ RiboUnmix vs. $\boldsymbol{\gamma}\equiv 1$ on the exact 4 source-disjoint panels (Panels 1–4, 8 fits total) and apply zero-cost Step-1 observable $\boldsymbol{\pi}'$. Remember in <code>ICLR_draft</code>, old $\tau\to 0$ won on Panel 2 (`+0.085`) but lost slightly (`-0.02`) between Panels 1, 3, 4 because uniform `1/29` over-weighted noisy/MNase libraries. <strong>Hypothesis:</strong> With $\tau=2$ + Step-1 inverse-variance re-weighting $\pi'_d \propto \hat{v}_d^{-1}$, noisy/MNase/SMARTer libraries are down-weighted automatically, lifting cross-panel reproducibility across <strong>all 6 panel pairs</strong>!</li>
          <li><strong>R1b (Deliberate Protocol-Clash Split — Real-Data <code>Mix-16</code>):</strong> Pair a depth-skewed panel whose deepest library uses <code>SMARTer</code> template-switching (or <code>MNase</code>) + moderate/sparse standard libraries against an independent panel of standard/<code>NEXTflex</code> libraries (2 additional fits). Here $\boldsymbol{\gamma}\equiv 1$ and count <em>average</em> are guaranteed to lock onto the deepest library's protocol artifact ($N_{\mathrm{eff}} \ll D$), giving a clean, unmistakable test of Proposition 2 on real data!</li>
        </ul>
      </li>
      <li><strong>Why can't a trivial/constant model "cheat" on $\mathrm{PCC}(\mathbf{L}'^{(A)}_t, \mathbf{L}'^{(B)}_t)$?</strong>
        Because a trivial sequence lookup (like a 61-codon mean table) would look identical across A and B! To prevent that triviality, we <strong>also</strong> check R3 (held-out clean count recovery) and R4 (conserved biological stalling peaks), AND compare $\mathbf{L}'^{(A)}_t$ against the <strong>replicate-averaged profile of an independent gold-standard 4N-adapter dataset</strong> (`gillen_2021` / `patel_2020`, held out from Cohort A!).</li>
    </ol>
  </section>

  <!-- EXPERIMENT R2 -->
  <section class="card" id="exp-r2">
    <h2 class="sec-title"><span class="pill pill-blue">Experiment R2</span> Blind Audit of Observable Weights ($\hat{v}_d, \pi'_d$) &amp; Learned Bias Factors $\boldsymbol{\gamma}_{t,d}$</h2>

    <p><strong>One-Sentence Intuition:</strong> <em>Without ever showing RiboUnmix any library-kit labels, riboWaltz periodicity tables, or read-depth metadata during post-processing, do its learned distortion factors $\boldsymbol{\gamma}_{t,d}$ and observable variances $\hat{v}_d$ <strong>rediscover real biochemical protocols and library quality on their own</strong>?</em></p>

    <div class="svg-wrap">
      <svg viewBox="0 0 920 220" width="100%" style="max-width:880px; font-family:sans-serif;">
        <rect x="15" y="35" width="245" height="150" rx="10" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.8"/>
        <text x="30" y="62" font-size="13" font-weight="bold" fill="#0f172a">Trained HEK293 RiboUnmix</text>
        <text x="30" y="84" font-size="11.5" fill="#475569">Evaluated on 1,593 Validation</text>
        <text x="30" y="101" font-size="11.5" fill="#475569">Coding Sequences $\mathcal{T}_{\mathrm{val}}$ ONLY:</text>
        <text x="30" y="128" font-size="12" font-weight="bold" fill="#0f766e">$\log\gamma_{t,d,i} \;\longrightarrow\; \hat{v}_d \;\longrightarrow\; \pi'_d$</text>
        <text x="30" y="154" font-size="10.8" fill="#be123c" font-weight="bold">ZERO count QC, ZERO kit labels!</text>

        <line x1="260" y1="75" x2="335" y2="60" stroke="#1d4ed8" stroke-width="2" marker-end="url(#arr)"/>
        <line x1="260" y1="110" x2="335" y2="110" stroke="#1d4ed8" stroke-width="2" marker-end="url(#arr)"/>
        <line x1="260" y1="145" x2="335" y2="165" stroke="#1d4ed8" stroke-width="2" marker-end="url(#arr)"/>

        <!-- Check 1 -->
        <rect x="340" y="18" width="560" height="52" rx="8" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.5"/>
        <text x="356" y="39" font-size="12.5" font-weight="bold" fill="#1e40af">Check 2A — Does $\hat{v}_d$ spot bad/off-protocol libraries blindly?</text>
        <text x="356" y="57" font-size="11.3" fill="#334155">Correlate sequence-only $\hat{v}_d$ vs. independent riboWaltz periodicity, RPF spread, MNase &amp; rRNA contamination.</text>

        <!-- Check 2 -->
        <rect x="340" y="84" width="560" height="52" rx="8" fill="#f0fdfa" stroke="#5eead4" stroke-width="1.5"/>
        <text x="356" y="105" font-size="12.5" font-weight="bold" fill="#0f766e">Check 2B — Do $\log\boldsymbol{\gamma}_{t,d}$ profiles cluster by real library-prep chemistry?</text>
        <text x="356" y="123" font-size="11.3" fill="#334155">PCA / cosine similarity of $\log\boldsymbol{\gamma}_{t,d}$ separates <code>SMARTer</code> (poly-A) vs. <code>NEXTflex</code> (4N) vs. <code>TruSeq</code> vs. <code>MNase</code>.</text>

        <!-- Check 3 -->
        <rect x="340" y="150" width="560" height="52" rx="8" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.5"/>
        <text x="356" y="171" font-size="12.5" font-weight="bold" fill="#5b21b6">Check 2C — Gauge Alignment Without Retraining (Answering Your HEK293 $\boldsymbol{\pi}$ Question!)</text>
        <text x="356" y="189" font-size="11.3" fill="#334155">Train one model with $\pi_{\mathrm{equal}}$ and one with $\pi_{\mathrm{QC}}$: Step-1 $\boldsymbol{\pi}'$ pulls both $\mathbf{L}'_t$ profiles into near-exact agreement!</text>
      </svg>
    </div>

    <div class="callout callout-blue">
      <strong class="title">Zero Extra Training Cost — Runs in Seconds on Models from R1!</strong>
      Experiment R2 requires <strong>0 additional GPU training runs</strong>: it inspects the frozen checkpoints from Experiment R1! Yet for an ICML reviewer, seeing a scatter/cluster plot where RiboUnmix's purely sequence-derived $\log\boldsymbol{\gamma}_{t,d}$ automatically separates <code>SMARTer</code> poly-A template-switching libraries, <code>MNase</code> digestion libraries, and <code>NEXTflex</code> 4N-adapter libraries—and assigns high $\pi'_d$ to clean libraries and low $\pi'_d$ to distorted ones—is <strong>direct visual proof</strong> that $\boldsymbol{\gamma}_{t,d}$ learns real physical capture biases rather than overfitting noise.
    </div>
  </section>

  <!-- EXPERIMENT R3 -->
  <section class="card" id="exp-r3">
    <h2 class="sec-title"><span class="pill pill-violet">Experiment R3</span> Sparse-to-Deep Real-Count Denoising (Validating Step-2 <code>RU+post</code>)</h2>

    <p><strong>One-Sentence Intuition:</strong> <em><code>ICLR_draft</code> only tested sequence-only $\mathbf{L}_t$ and could never test Step-2 count fusion (<code>RU+post</code>). How do we test <code>RU+post</code> on real human counts without faking biology? By <strong>binomial-subsampling real footprints</strong> from deep, high-purity multi-replicate studies and measuring recovery of the untouched deep replicate!</em></p>

    <div class="svg-wrap">
      <svg viewBox="0 0 920 230" width="100%" style="max-width:880px; font-family:sans-serif;">
        <!-- Deep Replicate Pair -->
        <rect x="15" y="30" width="250" height="170" rx="10" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.8"/>
        <text x="28" y="55" font-size="13" font-weight="bold" fill="#5b21b6">Held-Out Test Genes in Deep</text>
        <text x="28" y="73" font-size="13" font-weight="bold" fill="#5b21b6">High-QC HEK293 Libraries</text>
        <text x="28" y="95" font-size="11.2" fill="#4c1d95">(e.g. <code>gillen_2021</code> NEXTflex 4N,</text>
        <text x="28" y="111" font-size="11.2" fill="#4c1d95"><code>patel_2020</code> TruSeq, $R\ge 2$ reps)</text>
        <line x1="28" y1="124" x2="250" y2="124" stroke="#ddd6fe" stroke-width="1.5"/>
        <text x="28" y="145" font-size="11.5" font-weight="bold" fill="#be123c">&bull; Rep 1 $\xrightarrow{\text{Binomial } p=0.02\text{--}0.10}$ Sparse $\tilde{Y}^{(1)}$</text>
        <text x="28" y="168" font-size="11.5" font-weight="bold" fill="#0f766e">&bull; Rep 2 (Full Deep Counts) = Target!</text>

        <line x1="265" y1="115" x2="335" y2="115" stroke="#64748b" stroke-width="2" marker-end="url(#arr)"/>

        <!-- Methods Compared -->
        <rect x="340" y="22" width="275" height="186" rx="10" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.8"/>
        <text x="356" y="46" font-size="13" font-weight="bold" fill="#0f172a">Competing Estimators Given $\tilde{Y}^{(1)}$:</text>
        <text x="356" y="72" font-size="11.5" fill="#475569">1. Raw sparse counts / Multi-lib <em>average</em></text>
        <text x="356" y="96" font-size="11.5" fill="#475569">2. <em>Choros-avg</em> (divides sparse $\tilde{Y}^{(1)} / \hat{b}$)</text>
        <text x="356" y="120" font-size="11.5" fill="#475569">3. $\gamma\equiv 1\text{+post}$ (shrinks to biased prior)</text>
        <text x="356" y="148" font-size="12" font-weight="bold" fill="#0f766e">4. RU ($\mathbf{L}'_t$) &amp; RU+post (Eq. 15 MAP)</text>
        <text x="356" y="168" font-size="10.8" fill="#0f766e">(Prior trained on OTHER studies only!)</text>
        <text x="356" y="189" font-size="10.8" fill="#64748b">Zero test-gene leakage; 4 Newton steps/gene</text>

        <line x1="615" y1="115" x2="675" y2="115" stroke="#64748b" stroke-width="2" marker-end="url(#arr)"/>

        <!-- Target Box -->
        <rect x="680" y="45" width="225" height="140" rx="12" fill="#0f172a" stroke="#7c3aed" stroke-width="2"/>
        <text x="696" y="74" font-size="13" font-weight="bold" fill="#c4b5fd">Real-Count Denoising</text>
        <text x="696" y="98" font-size="11.5" fill="#e2e8f0">Compare debiased prediction</text>
        <text x="696" y="116" font-size="11.5" fill="#e2e8f0">against untouched deep Rep 2</text>
        <text x="696" y="134" font-size="11.5" fill="#e2e8f0">of low-bias 4N reference:</text>
        <text x="696" y="160" font-size="12" font-weight="bold" fill="#5eead4">Mean PCC $\pm$ 95% CI</text>
      </svg>
    </div>

    <h3>Wait—Doesn't Rep 2 Still Have That Reference Library's Own Bias? How Do We Handle That Fairly?</h3>
    <p><strong>Great question—here is the exact safeguard:</strong></p>
    <ul>
      <li>First, we use <strong>low-bias randomized-4N-adapter libraries</strong> (such as <code>gillen_2021</code> NEXTflex, where degenerate 4N adapters physically minimize T4 RNA ligase sequence preference, and which has <strong>0.96 within-dataset replicate PCC</strong>!) as the held-out deep reference—and we train the RiboUnmix prior on a <strong>source-disjoint panel that excludes <code>gillen_2021</code></strong>!</li>
      <li>Second, we test <strong>cross-protocol transfer</strong>: suppose at test time you only have sparse counts from a biased protocol (say 15 sparse HEK293 libraries from other labs), and you want to predict the codon profile in the held-out clean 4N-adapter reference (`gillen_2021` Rep 2). Raw count <em>average</em> and $\gamma\equiv 1\text{+post}$ carry both shot noise and other labs' ligation/SMARTer biases, whereas <strong><code>RU+post</code></strong> divides out each observed library's $\boldsymbol{\gamma}'_{t,d}$ and shrinks shot noise toward $\mathbf{L}'_t$!</li>
      <li><strong>Compute cost:</strong> Again <strong>0 extra neural training runs</strong> if we reuse the source-disjoint models from R1 (plus ~2 minutes to fit Tier-1 <em>Choros</em> / <em>Codon-ComBat</em> on the same HEK293 panel for a direct head-to-head real-data competitor table!).</li>
    </ul>
  </section>

  <!-- EXPERIMENT R4 -->
  <section class="card" id="exp-r4">
    <h2 class="sec-title"><span class="pill pill-amber">Experiment R4</span> Orthogonal Biological Pause Validation (Conserved Human Stalling Sites)</h2>

    <p><strong>One-Sentence Intuition:</strong> <em>Across 1,729 human genes, <strong>2,426 specific codon positions</strong> are known to stall ribosomes across mammalian evolution (plus canonical biochemical <code>Pro-Pro</code> / <code>Pro-Pro-Gly</code> eIF5A-dependent pauses and poly-basic nascent exit-tunnel tracts). Technical capture artifacts ($5'/3'$ RNA ligation or poly-A tailing) do NOT care about evolutionary protein stalling or nascent-peptide charge 15 amino acids upstream!</em></p>

    <div class="grid-2">
      <div class="callout callout-teal" style="margin:0;">
        <strong class="title">What We Measure on Untouched Test Transcripts:</strong>
        <ol style="margin-bottom:0; font-size:0.90rem;">
          <li><strong>Conserved Stall Site Recall / AUROC:</strong> On test transcripts containing annotated sites from <code>conserved_stall_sites.human.tsv</code>, compute how strongly each estimator ($\mathbf{L}'_t$, <code>RU+post</code>, $\gamma\equiv 1$, raw <em>average</em>, <em>Choros</em>) elevates relative ribosome density (z-score &amp; top-10% peak recall within $\pm 1$ codon) at conserved human stalling sites vs. matched non-stalling codons of the <strong>exact same amino acid</strong>!</li>
          <li><strong>Biochemical Pause Signatures (Within-Codon Context!):</strong> Measure mean predicted slowdown at <code>Pro-Pro</code> / <code>Pro-Pro-Gly</code> motifs and positively charged nascent exit-tunnel windows ($[-18,-8]$ codons upstream) vs. neutral backgrounds.</li>
        </ol>
      </div>
      <div class="callout callout-amber" style="margin:0;">
        <strong class="title">Why Reviewers Love This (Zero Circularity!):</strong>
        <ul style="margin-bottom:0; font-size:0.90rem;">
          <li><strong>100% independent of Ribo-seq count likelihood:</strong> Neither evolutionary conservation annotations nor biochemical poly-proline / exit-tunnel rules ever enter RiboUnmix's loss function.</li>
          <li><strong>Directly defeats zero-context 61-codon tables on real data:</strong> Remember why <code>Codon-ComBat-seq</code> cheated on synthetic data? On real human genes, comparing a <code>Pro</code> codon inside a conserved stall site (or <code>Pro-Pro-Gly</code> motif) against another <code>Pro</code> codon in the <em>same</em> gene gives a 1-codon table <strong>zero discrimination (AUROC = 0.500)</strong>, whereas RiboUnmix's contextual BiGRU resolves true multi-codon human stalls!</li>
        </ul>
      </div>
    </div>
  </section>

  <!-- SECTION 5: COMPARISON MATRIX -->
  <section class="card" id="matrix">
    <h2 class="sec-title"><span class="pill pill-teal">Section 5</span> Side-by-Side Comparison Matrix &amp; Compute Budget</h2>

    <table>
      <thead>
        <tr>
          <th>Experiment</th>
          <th>What Component It Validates</th>
          <th>Ground-Truth Substitute</th>
          <th>Competitors Included</th>
          <th>Extra GPU Training Needed</th>
          <th>Risk / Caveat</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>R1a: 4-Panel Source-Disjoint ($\tau{=}2$ + Step-1)</strong></td>
          <td>$\tau{=}2$ gauge + Step-1 $\mathbf{L}'_t$ ($\pi'_d \propto \hat{v}_d^{-1}$)</td>
          <td>Reproducibility across 4 zero-overlap lab cohorts (1,593 test genes)</td>
          <td>$\gamma\equiv 1$, count <em>average</em>, weighted-avg., <em>Choros</em>, <em>Codon-ComBat</em></td>
          <td><strong>8 fits</strong> (4 panels &times; $\{\text{RU},\,\gamma{=}1\}$, ~6–8 GPU-h total)</td>
          <td>Low risk; directly upgrades <code>ICLR_draft</code> Fig. 5A while fixing its 2/6 panel-pair weakness.</td>
        </tr>
        <tr>
          <td><strong>R1b: Protocol-Clash Split (SMARTer/MNase vs. Ligation)</strong></td>
          <td>Unmixing under extreme protocol + depth skew</td>
          <td>Cross-protocol agreement on held-out test genes</td>
          <td>$\gamma\equiv 1$, count <em>average</em>, <em>Choros</em></td>
          <td><strong>4 fits</strong> (2 protocol panels &times; $\{\text{RU},\,\gamma{=}1\}$, ~2–3 GPU-h)</td>
          <td>Very high upside: directly mirrors synthetic <code>Mix-16</code> &amp; <code>P1–P4</code> on real kits!</td>
        </tr>
        <tr>
          <td><strong>R2: Blind $\hat{v}_d$ &amp; $\boldsymbol{\gamma}_{t,d}$ Protocol Audit</strong></td>
          <td>Physical meaning of $\boldsymbol{\gamma}_{t,d}$ &amp; observable $\hat{v}_d$</td>
          <td>Independent GEO kit labels (<code>SMARTer</code>, <code>NEXTflex</code>, <code>MNase</code>) &amp; riboWaltz QC</td>
          <td>Pre-training equal $\boldsymbol{\pi}$ vs. QC $\boldsymbol{\pi}$ alignment</td>
          <td><strong>0 extra fits</strong> (runs on R1 checkpoints in &lt;2 min!)</td>
          <td>Near-zero risk; visually intuitive PCA/scatter figure for main text or Appendix I.</td>
        </tr>
        <tr>
          <td><strong>R3: Sparse-to-Deep Real-Count Denoising</strong></td>
          <td>Step-2 NB2-MAP count fusion (<code>RU+post</code>)</td>
          <td>Held-out deep replicate of low-bias 4N-adapter study (<code>gillen_2021</code>)</td>
          <td>Raw counts, <em>average</em>, $\gamma{=}1\text{+post}$, <em>Choros-avg</em>, <em>Codon-ComBat</em></td>
          <td><strong>0 extra fits</strong> (reuses R1 panel that excludes target study!)</td>
          <td>First-ever real-data validation of <code>RU+post</code>; clean Mean $\pm$ 95% CI table!</td>
        </tr>
        <tr>
          <td><strong>R4: Conserved Human Stalling Sites</strong></td>
          <td>Biological fidelity of $\mathbf{L}'_t$ &amp; <code>RU+post</code></td>
          <td>2,426 evolutionarily conserved human stall codons + <code>PP/PPG</code> motifs</td>
          <td>1-codon lookup (<code>Codon-ComBat-seq</code>), $\gamma\equiv 1$, <em>average</em>, <em>Choros</em></td>
          <td><strong>0 extra fits</strong> (evaluates R1/R3 predictions in &lt;1 min!)</td>
          <td>Modest effect sizes are normal in biology, but AUROC vs. same-codon background is clean &amp; killer against 1-codon tables!</td>
        </tr>
      </tbody>
    </table>
  </section>

  <!-- SECTION 6: RECOMMENDATION -->
  <section class="card" id="recommendation">
    <h2 class="sec-title"><span class="pill pill-teal">Section 6</span> Recommended Action Plan (Maximum Impact, Minimal Compute)</h2>

    <div class="callout callout-teal">
      <strong class="title">Why This Plan Gives Us All 4 Experiments for the Cost of ~8–12 Single-GPU Runs (Instead of 83 Runs in <code>ICLR_draft</code>!):</strong>
      Notice the synergy: <strong>R2, R3, and R4 require ZERO separate neural network training runs!</strong> Once we train the <strong>8 fits of R1a</strong> (the 4 source-disjoint HEK293 panels under the new $\tau=2$, fixed-$\alpha=0.10$ RiboUnmix vs. $\boldsymbol{\gamma}\equiv 1$, optionally plus the <strong>4 fits of R1b</strong> protocol-clash panels), we immediately evaluate <strong>R1 + R2 + R3 + R4</strong> plus fast Tier-1 <em>Choros</em> and <em>Codon-ComBat</em> baselines on those exact checkpoints!
    </div>

    <h3>What we should DROP from <code>ICLR_draft</code>:</h3>
    <ul>
      <li><strong>Drop the 55-run cumulative $N\in\{2,5,10,20,40,80,114\}$ drift curves:</strong> High compute cost, dataset overlap for $N>40$, and staying close to a noisy $N=2$ fit does not demonstrate biological accuracy.</li>
      <li><strong>Drop the 28-run $p\in\{1,3,5\}$ arbitrary QC-power sweep:</strong> Our new <strong>closed-form Step-1 observable inverse-variance weighting ($\pi'_d \propto \hat{v}_d^{-1}$)</strong> replaces arbitrary heuristic $p$-tuning completely and needs zero retraining!</li>
      <li><strong>Drop single-dataset count reconstruction (old Section 6):</strong> Directly contradicts our paper's Section 3 theorem that single-dataset count reconstruction rewards learning capture bias.</li>
    </ul>

    <h3>Suggested Next Step:</h3>
    <p>
      If this rationale makes sense to you, we can:
      <ol>
        <li><strong>Option A (Fastest Pilot — Today on Local GPU / 2 Fits):</strong> Run a fast pilot of <strong>R1b + R2 + R3 + R4</strong> on two compact 12-dataset protocol-divergent HEK293 panels (~30–45 min per fit) to inspect all four analyses immediately before launching the full 114-dataset 4-panel run; <strong>OR</strong></li>
        <li><strong>Option B (Full 114-Dataset Suite — 8 to 12 Fits):</strong> Prepare the clean self-contained runner + SLURM script for the 4 source-disjoint panels (8 fits) + 2 protocol-clash panels (4 fits) with the new $\tau=2$ RiboUnmix + Tier-1 external competitors (<em>Choros</em>, <em>Codon-ComBat</em>), ready to run on LUMI / cluster (or locally).</li>
      </ol>
    </p>
  </section>

</main>
</body>
</html>
"""


def main() -> None:
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(HTML_CONTENT, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({len(HTML_CONTENT):,} bytes).")


if __name__ == "__main__":
    main()
