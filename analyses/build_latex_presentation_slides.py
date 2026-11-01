#!/usr/bin/env python3
"""Construct native LaTeX Beamer slides (18 slides, 5 parts) with native pgfplots vector plots."""

import json
import os
import numpy as np

PROFILE_JSON = "analyses/artifacts/presentation_slide_profiles.json"
OUT_TEX = "Docs/RiboUnmix_v1_to_v2_Presentation_Slides.tex"


def pcc(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a0 = a - a.mean()
    b0 = b - b.mean()
    denom = np.linalg.norm(a0) * np.linalg.norm(b0)
    return float(np.dot(a0, b0) / denom) if denom > 0 else 0.0


def coords_str(ys, step=1, start_idx=1, xmax=None):
    """Format 1D array into pgfplots coordinates string (x, y)."""
    arr = np.asarray(ys, dtype=np.float64)
    if xmax is not None:
        arr = arr[:xmax]
    pts = [f"({start_idx + i},{arr[i]:.3f})" for i in range(0, len(arr), step)]
    return " ".join(pts)


def build_part1_and_part2(prof):
    t = prof["ENST00000672186.1"]
    # Window codons 1..120 for crisp vector readability across 186-codon CDS
    W_CODONS = 120

    old_K = np.asarray(t["old_K"], dtype=np.float64)
    old_q1 = np.asarray(t["old_replicate_1_mean_psite_occupancy"], dtype=np.float64)
    old_q2 = np.asarray(t["old_replicate_2_mean_psite_occupancy"], dtype=np.float64)
    old_q1 = old_q1 / old_q1.mean()
    old_q2 = old_q2 / old_q2.mean()
    old_qbar = 0.5 * (old_q1 + old_q2)
    old_qbar = old_qbar / old_qbar.mean()

    all_rules = [
        "3prime_aa", "3prime_cc", "3prime_gg", "3prime_uu",
        "5prime_aa", "5prime_cc", "5prime_gg", "5prime_uu",
        "gc_fraction_gt_0p7", "au_fraction_gt_0p7"
    ]
    b_mat = np.stack([np.asarray(t["old_biases"][r], dtype=np.float64) for r in all_rules], axis=0)
    mu_mat = np.array([(old_qbar * b) / np.mean(old_qbar * b) for b in b_mat])
    med_prof = np.median(mu_mat, axis=0)
    med_prof = med_prof / med_prof.mean()
    geom_prof = np.exp(np.mean(np.log(mu_mat), axis=0))
    geom_prof = geom_prof / geom_prof.mean()

    c_old_K = coords_str(old_K, xmax=W_CODONS)
    c_old_q1 = coords_str(old_q1, xmax=W_CODONS)
    c_old_q2 = coords_str(old_q2, xmax=W_CODONS)
    c_b_3p_cc = coords_str(t["old_biases"]["3prime_cc"], xmax=W_CODONS)
    c_b_5p_uu = coords_str(t["old_biases"]["5prime_uu"], xmax=W_CODONS)
    c_b_gc = coords_str(t["old_biases"]["gc_fraction_gt_0p7"], xmax=W_CODONS)
    c_b_au = coords_str(t["old_biases"]["au_fraction_gt_0p7"], xmax=W_CODONS)
    c_old_med = coords_str(med_prof, xmax=W_CODONS)
    c_old_geom = coords_str(geom_prof, xmax=W_CODONS)

    tex = r"""\documentclass[aspectratio=169,9pt]{beamer}
\usetheme{Madrid}
\usecolortheme{default}
\setbeamertemplate{navigation symbols}{}
\setbeamertemplate{footline}[frame number]

\usepackage{amsmath,amssymb,mathtools,bm}
\usepackage{booktabs,colortbl,multirow,array}
\usepackage{tikz}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usetikzlibrary{arrows.meta,positioning,shapes.geometric,calc}

\definecolor{navy}{RGB}{15,23,42}
\definecolor{slate}{RGB}{51,65,85}
\definecolor{sky}{RGB}{2,132,199}
\definecolor{emerald}{RGB}{5,150,105}
\definecolor{amber}{RGB}{217,119,6}
\definecolor{rose}{RGB}{225,29,72}
\definecolor{purple}{RGB}{126,34,206}
\definecolor{softbg}{RGB}{248,250,252}
\definecolor{rowhi}{RGB}{236,253,245}
\definecolor{rowwarn}{RGB}{255,241,242}

\setbeamercolor{structure}{fg=navy}
\setbeamercolor{frametitle}{bg=navy,fg=white}
\setbeamercolor{block title}{bg=slate,fg=white}
\setbeamercolor{block body}{bg=softbg,fg=black}
\setbeamercolor{block title alerted}{bg=rose,fg=white}
\setbeamercolor{block body alerted}{bg=rowwarn,fg=black}
\setbeamercolor{block title example}{bg=emerald,fg=white}
\setbeamercolor{block body example}{bg=rowhi,fg=black}

\title[RiboUnmix v1 $\to$ v2 \& Realistic TASEP Capture]{Unmixing Ribosome Profiling Biases:\\From Legacy Synthetic Data \& RiboUnmix v1\\to Realistic TASEP Capture \& RiboUnmix v2}
\subtitle{Mathematical Formulation, Identifiability Gauge Theory, Profile Visualizations \& Empirical Benchmarks}
\author[QueueingRiboAI]{QueueingRiboAI Research Group}
\date{October 2026}

\begin{document}

% ============================================================================
% SLIDE 1: TITLE & 5-PART NARRATIVE OVERVIEW
% ============================================================================
\begin{frame}
\titlepage
\vspace{-0.4cm}
\begin{center}
\begin{tikzpicture}[
  node distance=0.22cm,
  box/.style={rectangle, rounded corners=3pt, draw=navy!80, fill=softbg, text width=2.45cm, align=center, minimum height=1.15cm, font=\scriptsize},
  arr/.style={-{Stealth[length=2.0mm]}, thick, draw=sky}
]
\node[box, fill=amber!12] (p1) {\textbf{Part 1: Old Data}\\Deterministic $K_t$, dilute TASEP $q_t$, $>1\times$ sparse spikes $b_{t,d,i}$};
\node[box, fill=rose!12, right=of p1] (p2) {\textbf{Part 2: RiboUnmix v1}\\Symmetric $\tau=0$ geometric gauge \& why v1 loses to $\gamma=1$};
\node[box, fill=sky!12, right=of p2] (p3) {\textbf{Part 3: New Realistic Data}\\Epistatic $K_t$, 3-regime queueing $q_t^{(r)}$, 4 capture families $c_{t,d,i}\in(0,1]$};
\node[box, fill=purple!12, right=of p3] (p4) {\textbf{Part 4: v1 vs.\ v2 Math}\\R1 ($\tau=2$ conservation gauge), R2 ($\pi_d^{\text{score}}$), R3 ($\Omega_{d,t}$ coupling)};
\node[box, fill=emerald!15, right=of p4] (p5) {\textbf{Part 5: v2 Results}\\15/15 wins over v1, $\gamma=1$, and Average Pooling ($n=1{,}920$)};
\draw[arr] (p1) -- (p2);
\draw[arr] (p2) -- (p3);
\draw[arr] (p3) -- (p4);
\draw[arr] (p4) -- (p5);
\end{tikzpicture}
\end{center}
\end{frame}

% ============================================================================
% SLIDE 2: PART 1.1 — MATHEMATICAL CONSTRUCTION OF THE OLD SYNTHETIC DATA
% ============================================================================
\begin{frame}[shrink=8]{Part 1.1 — Mathematical Construction of the Old Synthetic Data (\texttt{Synthetic\_data})}
\begin{columns}[T,onlytextwidth]
\begin{column}{0.49\textwidth}
\begin{block}{1. Deterministic Local Elongation Target $K_t$ ($\le 7$ codons)}
Base codon dwell $\tau_{t,i}^{(0)} \in [0.05, 0.20]\text{ s}$ from human tAI weight $w(c_{t,i})$, plus 13 deterministic Boolean triggers $\mathcal{R}_m$ within $[i-3, i+3]$:
\vspace{-0.15cm}
\begin{align*}
\tau_{t,i}^{(0)} &= 0.05 + 0.15\,\frac{w_{\max} - w(c_{t,i})}{w_{\max} - w_{\min}}, \\
\tau_{t,i} &= \tau_{t,i}^{(0)} + \sum_{m=1}^{13} \Delta\tau_m\,\mathbb{I}\!\left[\mathcal{R}_m(c_{t,i-3:i+3})\right], \\
K_{t,i} &= \frac{\tau_{t,i}}{\frac{1}{L_t}\sum_{j=1}^{L_t}\tau_{t,j}}, \qquad \langle K_t\rangle_t = 1.
\end{align*}
\vspace{-0.25cm}
\begin{itemize}\scriptsize
  \item \textbf{Zero stochasticity}: \texttt{seed=42} is declared but never called; $K_{t,i}$ is a 100\% deterministic function of local $\le 7$-codon sequence.
\end{itemize}
\end{block}

\begin{block}{2. Legacy Gillespie TASEP Replicas $q_t^{(1)}, q_t^{(2)}$}
Initiation interval $I_t$ mapped from empirical TE residuals:
\vspace{-0.15cm}
\[
\log_{10} I_t = 1.314 - 0.5\,\text{TE}_t, \qquad q_{t,i}^{(r)} = \frac{O_{t,i}^{(r)}}{\frac{1}{L_t}\sum_{j=1}^{L_t} O_{t,j}^{(r)}}.
\]
\vspace{-0.25cm}
\begin{itemize}\scriptsize
  \item \textbf{79.3\% missing TE imputed as $\text{TE}_t=0 \implies I_t = 20.61\text{ s}$} ($83\times$ slower than codon dwell $\implies$ collision-free dilute regime).
  \item Fixed $N_{\text{ribo}}=3000$ ($1500+1500$); the \textbf{exact same two $(q_t^{(1)}, q_t^{(2)})$ profiles} are reused across all 10 bias libraries and 3 depths.
\end{itemize}
\end{block}
\end{column}

\begin{column}{0.49\textwidth}
\begin{block}{3. Ten Sparse Multiplicative Amplification Rules \& NB2 Counts}
Each library $d \in \{1,\dots,10\}$ applies a positive additive boost on a $30\text{-nt}$ window ($[-15, +14]\text{ nt}$ around P-site $i$):
\vspace{-0.15cm}
\begin{align*}
b_{t,d,i} &= 1 + \text{added\_bias}_{t,d,i} \in \{1.0\} \cup [2.8,\, 7.4], \\
\mu_{t,d,i}^{(r,\text{raw})} &= q_{t,i}^{(r)}\,b_{t,d,i}, \\
\mu_{t,d,i}^{(r,\text{scaled})} &= C \cdot L_t \cdot \frac{q_{t,i}^{(r)}\,b_{t,d,i}}{\sum_{j=1}^{L_t} q_{t,j}^{(r)}\,b_{t,d,j}}, \quad C \in \{0.25, 2, 20\}, \\
Y_{t,d,i}^{(r)} &\sim \text{NB2}\!\left(\mu_{t,d,i}^{(r,\text{scaled})},\, \alpha=0.1\right).
\end{align*}
\vspace{-0.3cm}
\scriptsize
\begin{tabular}{lccc}
\toprule
\textbf{Bias Family (10 Rules)} & \textbf{Trigger} & \textbf{Active $b_{t,d,i}$} & \textbf{Affected \%} \\
\midrule
4 \texttt{3prime\_aa/cc/gg/uu} & $3'$ dinuc $+12\text{..}+14$ & $3.0\times\text{--}6.0\times$ & $5.15\text{--}8.42\%$ \\
4 \texttt{5prime\_aa/cc/gg/uu} & $5'$ dinuc $-15\text{..}-13$ & $3.2\times\text{--}5.8\times$ & $5.72\text{--}9.35\%$ \\
\texttt{gc\_fraction\_gt\_0p7} & Window $\text{GC}>0.70$ & $5.2\times$ & $7.15\%$ \\
\texttt{au\_fraction\_gt\_0p7} & Window $\text{AU}>0.70$ & $7.2\times$ & $2.35\%$ \\
\midrule
\textbf{Compendium Mean} & \textbf{93.61\% at $b=1.0$} & $\mathbf{4.99\times}$ & $\mathbf{6.39\%}$ \\
\bottomrule
\end{tabular}
\end{block}
\end{column}
\end{columns}
\end{frame}

% ============================================================================
% SLIDE 3: PART 1.2 — VISUALIZING OLD K_t, q_t, AND SPARSE BIASES (PGFPLOTS)
% ============================================================================
\begin{frame}[shrink=6]{Part 1.2 — Profile Visualizations of Old \texttt{Synthetic\_data} (\texttt{ENST00000672186.1})}
\vspace{-0.2cm}
\begin{center}
\begin{tikzpicture}
% Panel A: K_t vs q_t^(1), q_t^(2)
\begin{axis}[
  name=axA,
  width=13.8cm, height=2.25cm,
  xmin=1, xmax=120, ymin=0, ymax=2.7,
  ylabel={\scriptsize Norm.\ Shape},
  title={\scriptsize \textbf{A. Old Kinetic Target $K_t$ vs.\ Legacy TASEP Replicas $q_t^{(1)}, q_t^{(2)}$} ($I_t=20.61\text{ s}$ dilute $\implies \text{PCC}(K_t, \bar{q}_t)=0.9690$, $\text{PCC}(q^{(1)},q^{(2)})=0.9963$)},
  title style={yshift=-4pt},
  tick label style={font=\tiny},
  xticklabel=\empty,
  grid=major, grid style={gray!20},
  legend style={at={(0.99,0.95)},anchor=north east,font=\tiny,legend columns=3,draw=none,fill=white!80}
]
\addplot[sky, line width=0.7pt] coordinates {""" + c_old_q1 + r"""};
\addlegendentry{$q_t^{(1)}$ (rep 1)}
\addplot[purple, line width=0.7pt, dashed] coordinates {""" + c_old_q2 + r"""};
\addlegendentry{$q_t^{(2)}$ (rep 2)}
\addplot[amber, line width=1.1pt] coordinates {""" + c_old_K + r"""};
\addlegendentry{Ground-truth $K_t$}
\end{axis}

% Panel B: Sparse Added Biases b_{t,d,i}
\begin{axis}[
  name=axB, at={(axA.below south west)}, anchor=above north west, yshift=-0.06cm,
  width=13.8cm, height=2.25cm,
  xmin=1, xmax=120, ymin=0.7, ymax=7.6,
  ylabel={\scriptsize $b_{t,d,i}$},
  title={\scriptsize \textbf{B. Multiplicative Bias Multipliers $b_{t,d,i} = 1 + \text{added\_bias}_{t,d,i} \in [2.8, 7.4]$} (\textbf{93.61\% of Codons Sit Untouched at $b_{t,d,i} = 1.00$!})},
  title style={yshift=-4pt},
  tick label style={font=\tiny},
  xticklabel=\empty,
  grid=major, grid style={gray!20},
  legend style={at={(0.99,0.95)},anchor=north east,font=\tiny,legend columns=4,draw=none,fill=white!80}
]
\addplot[sky, line width=0.8pt] coordinates {""" + c_b_3p_cc + r"""};
\addlegendentry{\texttt{3prime\_cc} ($5.5\times$)}
\addplot[purple, line width=0.8pt] coordinates {""" + c_b_5p_uu + r"""};
\addlegendentry{\texttt{5prime\_uu} ($5.8\times$)}
\addplot[amber, line width=0.8pt] coordinates {""" + c_b_gc + r"""};
\addlegendentry{\texttt{gc\_gt\_0p7} ($5.2\times$)}
\addplot[rose, line width=0.8pt] coordinates {""" + c_b_au + r"""};
\addlegendentry{\texttt{au\_gt\_0p7} ($7.2\times$)}
\end{axis}

% Panel C: Positionwise Median vs Geometric Reference H_t vs True K_t
\begin{axis}[
  name=axC, at={(axB.below south west)}, anchor=above north west, yshift=-0.06cm,
  width=13.8cm, height=2.25cm,
  xmin=1, xmax=120, ymin=0, ymax=2.7,
  xlabel={\scriptsize Codon Position $i$ along CDS (\texttt{ENST00000672186.1}, first 120 of 186 codons shown)},
  ylabel={\scriptsize Consensus},
  title={\scriptsize \textbf{C. Consequence of 93.61\% Sparsity}: Positionwise Median Collapses onto $K_t$ ($0.9992$ dataset PCC), while Geometric $H_t^{(10)}$ Retains $b^{1/10}$ Spike Bumps},
  title style={yshift=-4pt},
  tick label style={font=\tiny},
  grid=major, grid style={gray!20},
  legend style={at={(0.99,0.95)},anchor=north east,font=\tiny,legend columns=3,draw=none,fill=white!80}
]
\addplot[rose, line width=0.85pt] coordinates {""" + c_old_geom + r"""};
\addlegendentry{Geometric Ref $H_t^{(10)}$ (retains $b^{1/10}$)}
\addplot[amber, line width=1.1pt] coordinates {""" + c_old_K + r"""};
\addlegendentry{True $K_t$}
\addplot[emerald, line width=0.95pt, dashed] coordinates {""" + c_old_med + r"""};
\addlegendentry{Positionwise Median ($\text{PCC}=0.9992$)}
\end{axis}
\end{tikzpicture}
\end{center}
\end{frame}

% ============================================================================
% SLIDE 4: PART 1.3 — FIVE STRUCTURAL FLAWS OF THE OLD SYNTHETIC DATA
% ============================================================================
\begin{frame}[shrink=6]{Part 1.3 — Five Physical \& Statistical Pathologies of \texttt{Synthetic\_data}}
\scriptsize
\begin{table}
\centering
\renewcommand{\arraystretch}{1.22}
\begin{tabular}{p{2.9cm}p{4.3cm}p{3.6cm}p{2.9cm}}
\toprule
\textbf{Pathology} & \textbf{Mathematical / Generative Cause} & \textbf{Empirical Audit Metric} & \textbf{Consequence for Modeling} \\
\midrule
\textbf{1. 100\% Deterministic Local $K_t$ Shortcut} & $K_{t,i}$ depends purely on a $\le 7$-codon window with zero epistatic or stochastic variance. & Supervised 2-layer BiGRU on codon IDs gets $\mathbf{\text{PCC}=0.999985}$ ($R^2=0.99997$). & Sequence trunk can memorize $K_t$ without unmixing count profiles. \\
\rowcolor{softbg}
\textbf{2. Dilute Imputed TASEP \& Reused $q_t^{(r)}$} & $79.3\%$ of genes use $I_t=20.61\text{ s}$; identical $(q_t^{(1)}, q_t^{(2)})$ reused across all 10 conditions. & Median $\text{PCC}(K_t, \bar{q}_t) = \mathbf{0.9628}$; zero biological variation across libraries. & Never tests de-queueing of ribosome traffic jams or cross-library replica noise. \\
\textbf{3. $>1\times$ Count Boost Violates Mass Conservation} & $b_{t,d,i} \in [2.8, 7.4] > 1$ creates footprints out of thin air instead of thinning $c_{t,d,i} \in (0,1]$. & Pre-normalization mass inflated by $\mathbf{+14.0\%\text{ to }+37.9\%}$ (\texttt{3prime\_cc}: $1.379\times$). & Artificially \textbf{increases} Poisson/NB2 SNR at biased sites instead of causing dropouts! \\
\rowcolor{softbg}
\textbf{4. Extreme Sparsity ($6.39\%$ Biased Sites)} & $93.61\%$ of codon positions have $b_{t,d,i}=1.00$; $98.99\%$ of codons hit by $\le 2/10$ rules. & Non-learned \textbf{Positionwise Median} across 10 libraries gets $\mathbf{\text{PCC}=0.9992}$. & Trivial robust statistics beat neural unmixing ($0.9992$ vs.\ v1 $0.9714$). \\
\textbf{5. Post-Product Mean-One Distortion} & $\mu_{t,d,i} \propto \frac{q_{t,i} b_{t,d,i}}{\langle q_t b_{t,d}\rangle_t}$ divides all codons by bias-inflated transcript mass $\langle q_t b_{t,d}\rangle_t$. & Unbiased ($b=1$) codons depressed to $1/\langle q_t b_{t,d}\rangle_t \in \mathbf{[0.73, 0.88]}$. & Couples every unbiased codon's scale to global transcript motif composition. \\
\bottomrule
\end{tabular}
\end{table}

\begin{alertblock}{Why We Needed a New Benchmark \& Model Reformulation}
Because $93.61\%$ of codons in \texttt{Synthetic\_data} are untouched ($b=1.0$) and the remaining $6.39\%$ are upward spikes ($b>1$), any model that averages log-counts across $N$ libraries passively dilutes isolated spikes by $1/N$ ($\text{PCC}\to 0.9693$) without solving real Ribo-seq capture dropouts ($c_{t,d,i}\to 0$) or 10-codon traffic jams.
\end{alertblock}
\end{frame}

% ============================================================================
% SLIDE 5: PART 2.1 — MATHEMATICAL FORMULATION OF RIBOUNMIX V1
% ============================================================================
\begin{frame}{Part 2.1 — RiboUnmix v1: Mathematical Formulation \& Symmetric Geometric Gauge}
\begin{columns}[T,onlytextwidth]
\begin{column}{0.51\textwidth}
\begin{block}{1. Observation Factorization \& Plug-In Scale $S_{t,d}^{(r)}$}
For transcript $t$, dataset $d \in \{1,\dots,D\}$, replica $r$, and codon $i \in \{1,\dots,L_t\}$:
\vspace{-0.15cm}
\[
\mu_{t,d,i}^{(r)} = S_{t,d}^{(r)} \cdot L_{t,i} \cdot \gamma_{t,d,i}, \qquad S_{t,d}^{(r)} = \frac{1}{L_t}\sum_{j=1}^{L_t} Y_{t,d,j}^{(r)}.
\]
\vspace{-0.25cm}
\begin{itemize}\scriptsize
  \item \textbf{Shared biological trunk $L_t$} (2-layer BiGRU on codon IDs + log-count skip), normalized by \textbf{arithmetic mean-one}:
  \[
  L_{t,i} = \frac{\tilde{L}_{t,i}}{\frac{1}{L_t}\sum_{j=1}^{L_t} \tilde{L}_{t,j}} > 0 \implies \langle L_t\rangle_t = \frac{1}{L_t}\sum_{i=1}^{L_t} L_{t,i} = 1.
  \]
\end{itemize}
\end{block}

\begin{block}{2. Composite Training Loss $\mathcal{L}_{\text{v1}}$}
\vspace{-0.25cm}
\begin{align*}
\mathcal{L}_{\text{v1}} &= w_{\text{NB}}\,\mathcal{L}_{\text{NB2}}\!\left(Y,\, \mu,\, \alpha_{\text{detached}}\right) + w_{\text{pcc}}\!\left(1 - \text{PCC}(Y, \mu)\right) \\
&\quad + w_{\text{mse}}\,\text{MSE}\!\left(\frac{Y}{S},\, L\gamma\right) + \lambda_\gamma \|\log \gamma\|_2^2.
\end{align*}
\end{block}
\end{column}

\begin{column}{0.47\textwidth}
\begin{block}{3. Dual Symmetric Geometric Centering of $\gamma_{t,d,i}$}
Raw bias logits $u_{t,d,i}$ from the dataset-conditioned head undergo two sequential log-space projections:
\vspace{-0.1cm}
\begin{enumerate}\scriptsize
  \item \textbf{Cross-dataset log-centering ($\tau=0$)}:
  \[
  u_{t,d,i}^{\text{centered}} = u_{t,d,i} - \sum_{d'=1}^{D} \pi_{d'}\,u_{t,d',i}, \qquad \sum_{d=1}^{D}\pi_d = 1.
  \]
  \item \textbf{Positional log-centering along transcript $t$}:
  \[
  \log \gamma_{t,d,i} = u_{t,d,i}^{\text{centered}} - \frac{1}{L_t}\sum_{j=1}^{L_t} u_{t,d,j}^{\text{centered}}.
  \]
\end{enumerate}
\vspace{-0.15cm}
This enforces \textbf{two hard geometric-mean-one identities}:
\[
\boxed{\prod_{d=1}^{D} \gamma_{t,d,i}^{\pi_d} = 1 \quad (\forall t,i), \qquad \left(\prod_{i=1}^{L_t} \gamma_{t,d,i}\right)^{\!1/L_t} = 1 \quad (\forall t,d).}
\]
\end{block}
\end{column}
\end{columns}
\end{frame}

% ============================================================================
% SLIDE 6: PART 2.2 — SIX FUNDAMENTAL MODELING ISSUES OF RIBOUNMIX V1
% ============================================================================
\begin{frame}[shrink=8]{Part 2.2 — Six Fundamental Mathematical \& Physical Flaws of RiboUnmix v1}
\begin{columns}[T,onlytextwidth]
\begin{column}{0.51\textwidth}
\begin{alertblock}{1. Symmetric Geometric Centering ($\tau=0$) \& Dropout Blow-Up}
For any positive profiles $M_{t,d,i} \propto B_{t,i}\,b_{t,d,i}$, enforcing $\sum_{d=1}^D \pi_d \log \gamma_{t,d,i} = 0$ uniquely locks $L_t$ to the \textbf{geometric reference} $H_t(\pi)$:
\[
H_{t,i}(\pi) = \frac{B_{t,i}\,G_{t,i}(\pi)}{\langle B_t\,G_t(\pi)\rangle_t}, \qquad G_{t,i}(\pi) = \prod_{d=1}^{D} b_{t,d,i}^{\pi_d} = \exp\!\left(\sum_{d=1}^{D} \pi_d \log b_{t,d,i}\right).
\]
\begin{itemize}\scriptsize
  \item \textbf{Catastrophic one-sided dropout sensitivity}: Under physical capture $b_{t,d,i} \in (0,1]$, if even \textbf{one} protocol drops out ($b_{t,d,i} \to 0$), then $\log b_{t,d,i} \to -\infty$ and $\frac{\partial G_{t,i}}{\partial b_{t,d,i}} = \frac{\pi_d G_{t,i}}{b_{t,d,i}} \to \infty$, dragging $H_{t,i}(\pi) \to 0$!
  \item Conversely, under upward spikes $b_{t,d,i} > 1$, $G_{t,i} = b^{1/D}$ retains a permanent residual spike unless biases exactly cancel ($\prod_d b_d^{\pi_d} \equiv c_t$).
\end{itemize}
\end{alertblock}

\begin{block}{2. AM--GM Scale Contradiction ($+10.6\%$ Count Inflation)}
Because $\langle L_t\rangle_t = 1$ (arithmetic) while $\langle \log \gamma_{t,d}\rangle_t = 0$ (geometric), Jensen's inequality forces $\langle \gamma_{t,d}\rangle_t = \frac{1}{L_t}\sum_i e^{\log \gamma_{t,d,i}} > 1$:
\[
\frac{1}{L_t}\sum_{i=1}^{L_t} \mu_{t,d,i}^{(r)} = S_{t,d}^{(r)}\,\langle L_t \gamma_{t,d}\rangle_t > S_{t,d}^{(r)} \implies \texttt{count\_mean\_ratio} = \mathbf{1.1060}.
\]
\end{block}
\end{column}

\begin{column}{0.47\textwidth}
\begin{block}{3. Plug-In Scale $S_{t,d}^{(r)} = \bar{Y}_{t,d}^{(r)}$ Leakage \& Zero-Collapse}
\begin{itemize}\scriptsize
  \item $\mathbb{E}[S_{t,d}^{(r)}] \propto \langle q_t b_{t,d}\rangle_t$ absorbs protocol bias mass into the scale factor before unmixing.
  \item At low depth $C=0.25$ ($63.8\%$ of transcripts have $\bar{Y} < 0.25$), sampling noise and zeros destabilize $\mu_{t,d,i}^{(r)}$ and $\text{MSE}(Y/S, L\gamma)$.
\end{itemize}
\end{block}

\begin{block}{4. Weights $\pi_d$ Change the Representable Model Class}
Changing $\pi_d$ alters the projection subspace $\sum_d \pi_d \log \gamma_{t,d,i} = 0$, changing the representable target $H_t(\pi)$ rather than reweighting a fixed conservation law.
\end{block}

\begin{block}{5. Raw-Count PCC Loss Dominance \& 6. Detached $\alpha$}
\begin{itemize}\scriptsize
  \item Linear-space $\text{PCC}(Y, \mu)$ is dominated by high-count artifact spikes ($5\times\text{--}7\times$).
  \item \texttt{alpha.detach()} in $\mathcal{L}_{\text{NB2}}$ blocks overdispersion curvature gradients from regularizing $L_t$.
\end{itemize}
\end{block}
\end{column}
\end{columns}
\end{frame}

% ============================================================================
% SLIDE 7: PART 2.3 — RIBOUNMIX V1 RESULTS ON OLD SYNTHETIC_DATA
% ============================================================================
\begin{frame}{Part 2.3 — RiboUnmix v1 on Old Data: Passive $1-1/N$ Dilution \& Biased-Site Collapse}
\begin{columns}[T,onlytextwidth]
\begin{column}{0.52\textwidth}
\begin{tikzpicture}
\begin{axis}[
  width=7.4cm, height=4.8cm,
  xmin=1, xmax=10, ymin=0.60, ymax=1.02,
  xlabel={\scriptsize Number of Pooled Libraries $N$ ($C=2.0$ reads/codon)},
  ylabel={\scriptsize Median Test $\text{PCC}(\hat{L}_t, K_t)$},
  title={\scriptsize \textbf{A. v1 Tracks Passive $1-1/N$ Geometric Dilution $H_t^{(N)}$}},
  xtick={1,2,3,5,7,10},
  tick label style={font=\tiny},
  grid=major, grid style={gray!25},
  legend style={at={(0.98,0.04)},anchor=south east,font=\tiny,draw=none,fill=white!85}
]
\addplot[emerald, line width=1.0pt, dashed, mark=square*, mark size=1.5pt] coordinates {
  (1,0.6400) (2,0.7950) (3,0.9965) (5,0.9988) (7,0.9991) (10,0.9992)
};
\addlegendentry{Positionwise Median ($0.9992$)}
\addplot[sky, line width=1.2pt, mark=*, mark size=1.8pt] coordinates {
  (1,0.6590) (2,0.8065) (3,0.8698) (5,0.9355) (7,0.9557) (10,0.9714)
};
\addlegendentry{RiboUnmix v1 $\text{PCC}(L_t, K_t)$}
\addplot[rose, line width=1.0pt, densely dotted, mark=triangle*, mark size=1.8pt] coordinates {
  (1,0.6400) (2,0.7950) (3,0.8620) (5,0.9310) (7,0.9520) (10,0.9693)
};
\addlegendentry{Noiseless Geometric $H_t^{(N)}$ ($0.9693$)}
\end{axis}
\end{tikzpicture}
\end{column}

\begin{column}{0.46\textwidth}
\begin{block}{What RiboUnmix v1 Actually Learns on \texttt{Synthetic\_data}}
\scriptsize
\begin{tabular}{lcc}
\toprule
\textbf{Evaluation Slice ($C=2.0$)} & \textbf{RiboUnmix v1} & \textbf{Interpretation} \\
\midrule
Unbiased Codons ($93.61\%$) & $\mathbf{0.9718}$ & Memorized by BiGRU \\
Biased Codons: \texttt{3prime\_four} ($N=4$) & \textcolor{rose}{$\mathbf{0.4918}$} & Retains $b^{1/4}$ spike \\
Biased Codons: \texttt{all\_ten} ($N=10$) & \textcolor{rose}{$\mathbf{0.6634}$} & Retains $b^{1/10}$ spike \\
\midrule
Depth $C=0.25$ (\texttt{all\_ten}) & $0.9685$ & \multirow{3}{*}{\shortstack[c]{Complete depth\\insensitivity over\\$80\times$ read range!}} \\
Depth $C=2.0$ (\texttt{all\_ten}) & $0.9714$ & \\
Depth $C=20.0$ (\texttt{all\_ten}) & $0.9679$ & \\
\bottomrule
\end{tabular}
\end{block}

\begin{alertblock}{Key Diagnostic Finding}
RiboUnmix v1's $0.659 \to 0.971$ curve is \textbf{passive geometric dilution} ($b^{1/N} \to 1$ as $N\to 10$ across non-overlapping sparse rules), leaving $33.7\%\text{--}50.8\%$ residual error directly at biased sites.
\end{alertblock}
\end{column}
\end{columns}
\end{frame}

% ============================================================================
% SLIDE 8: PART 2.4 — THE TARGET PARADOX: V1 VS. GAMMA=1 & AVERAGE POOLING
% ============================================================================
\begin{frame}[shrink=10]{Part 2.4 — The Target Paradox: Why RiboUnmix v1 Loses to $\gamma=1$ on $\text{PCC}(L_t, K_t)$}
\scriptsize
\begin{block}{A. Controlled 2-Library Regimes at $C=2.0$ (\texttt{fitted\_kinetic\_alignment\_summary.csv} \& \texttt{method\_summary.csv})}
\centering
\renewcommand{\arraystretch}{1.10}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccccc}
\toprule
\textbf{Regime ($N=2, C=2.0$)} & \textbf{Oracle $\text{PCC}(H_t, \bar{q}_t)$} & \textbf{Avg Pool $\text{PCC}(\text{Pool}, \bar{q}_t)$} & \textbf{v1 Count NLL} & \textbf{$\gamma=1$ Count NLL} & \textbf{v1 $\text{PCC}(L_t, H_t)$} & \textbf{v1 $\text{PCC}(L_t, K_t)$} & \textbf{$\gamma=1$ $\text{PCC}(L_t, K_t)$} & \textbf{Winner on $K_t$} \\
\midrule
\texttt{no\_bias} ($b_A=b_B=1$) & $1.0000$ & $0.7940$ & $1.6815$ & $1.6814$ & $0.9612$ & $0.9971$ & $0.9971$ & Tie \\
\texttt{complementary} ($b_A b_B \equiv 1$) & $1.0000$ & $0.7830$ & $\mathbf{1.6713}$ & $1.7662$ & $0.9609$ & $\mathbf{0.9972}$ & $0.9918$ & \textcolor{emerald}{\textbf{v1 ($+0.0054$)}} \\
\rowcolor{rowwarn}
\texttt{partial\_cancel} ($b_A b_B \neq 1$) & $0.9663$ & $0.7743$ & $\mathbf{1.6626}$ & $1.7547$ & $\mathbf{0.9618}$ & $0.9638$ & $\mathbf{0.9783}$ & \textcolor{rose}{\textbf{$\gamma=1$ ($+0.0145$)}} \\
\rowcolor{rowwarn}
\texttt{common\_artifact} ($b_A=b_B$) & $0.8517$ & $0.6992$ & $1.6305$ & $1.6305$ & $\mathbf{0.9678}$ & $0.8402$ & $\mathbf{0.8428}$ & \textcolor{rose}{\textbf{$\gamma=1$ ($+0.0026$)}} \\
\bottomrule
\end{tabular}}
\end{block}

\vspace{-0.15cm}
\begin{block}{B. 5-Panel Old Benchmark ($C=2.0$, $n=1{,}920$) \& 16-Library Capture Control: v1 vs.\ $\gamma=1$ vs.\ Average Pooling}
\centering
\renewcommand{\arraystretch}{1.10}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccc}
\toprule
\textbf{Panel ($C=2.0$ reads/codon)} & \textbf{Avg Pooling (\texttt{pool\_equal})} & \textbf{RiboUnmix v1 Gauge (\texttt{norm\_gamma\_eq})} & \textbf{$\gamma=1$ Model (\texttt{norm\_unity})} & \textbf{$\Delta(\text{v1} - \gamma{=}1)$} & \textbf{Why v1 Loses to $\gamma=1$ on $\text{PCC}(L_t, K_t)$} \\
\midrule
\texttt{three\_prime\_four} ($D=4$) & $0.6736$ & $0.7131$ & $\mathbf{0.8434}$ & \textcolor{rose}{$-0.1303$} & $H_t^{\text{geom}}$ locks in $b^{1/4}$ spikes; $\gamma=1$ BiGRU smooths them \\
\texttt{five\_prime\_four} ($D=4$) & $0.6844$ & $0.6929$ & $\mathbf{0.8369}$ & \textcolor{rose}{$-0.1440$} & $H_t^{\text{geom}}$ locks in $b^{1/4}$ spikes; $\gamma=1$ BiGRU smooths them \\
\texttt{end\_eight} ($D=8$) & $0.7717$ & $0.7618$ & $\mathbf{0.9036}$ & \textcolor{rose}{$-0.1418$} & Post-product normalization distorts $H_t^{\text{geom}}$ \\
\texttt{composition\_two} ($D=2$) & $0.6634$ & $0.7429$ & $\mathbf{0.8404}$ & \textcolor{rose}{$-0.0975$} & 2-library geometric mean retains $b^{1/2}$ spikes \\
\texttt{all\_ten} ($D=10$) & $0.8028$ & $0.7965$ & $\mathbf{0.9233}$ & \textcolor{rose}{$-0.1268$} & $\gamma=1$ amortizes across $93.61\%$ unbiased sites \\
\rowcolor{rowwarn}
\textbf{16-Lib Capture Control} ($D=16$) & $0.8412$ & $0.8885$ ($\text{PCC}(L,H)=0.9987$) & $\mathbf{0.9097}$ & \textcolor{rose}{$-0.0212$} & Dropouts $c_{t,d,i}\to 0$ drag $H_t^{\text{geom}}$ down ($\text{PCC}(H,K)=0.8870$)! \\
\bottomrule
\end{tabular}}
\end{block}
\end{frame}
"""
    return tex


def build_part3(prof):
    t_hq = prof["ENST00000672186.1"]
    t_dil = prof["ENST00000453943.6"]
    W_CODONS = 100

    c_new_K = coords_str(t_hq["new_K"], xmax=W_CODONS)
    c_new_q1 = coords_str(t_hq["new_q1"], xmax=W_CODONS)
    c_new_q2 = coords_str(t_hq["new_q2"], xmax=W_CODONS)
    c_new_qbar = coords_str(t_hq["new_qbar"], xmax=W_CODONS)

    c_dil_K = coords_str(t_dil["new_K"], xmax=W_CODONS)
    c_dil_qbar = coords_str(t_dil["new_qbar"], xmax=W_CODONS)

    # Capture retention curves c_{t,d,i} in (0, 1] for the 4 families on ENST00000672186.1
    # new_capture[mech] has shape (16, L_t); libraries 0..3 = A1, A2, B1, B2
    c_p1_a1 = coords_str(t_hq["new_capture"]["proposal1_end_motifs"][0], xmax=W_CODONS)
    c_p1_b1 = coords_str(t_hq["new_capture"]["proposal1_end_motifs"][2], xmax=W_CODONS)
    c_p2_a1 = coords_str(t_hq["new_capture"]["proposal2_variable_fragments"][0], xmax=W_CODONS)
    c_p2_b1 = coords_str(t_hq["new_capture"]["proposal2_variable_fragments"][2], xmax=W_CODONS)
    c_p3_a1 = coords_str(t_hq["new_capture"]["proposal3_length_gc_pair"][0], xmax=W_CODONS)
    c_p3_b1 = coords_str(t_hq["new_capture"]["proposal3_length_gc_pair"][2], xmax=W_CODONS)
    c_p4_a1 = coords_str(t_hq["new_capture"]["proposal4_protocol_families"][0], xmax=W_CODONS)
    c_p4_b1 = coords_str(t_hq["new_capture"]["proposal4_protocol_families"][2], xmax=W_CODONS)

    tex = r"""
% ============================================================================
% SLIDE 9: PART 3.1 — NEW REALISTIC SYNTHETIC DATA: STAGE 1 (K_t) & STAGE 2 (q_t)
% ============================================================================
\begin{frame}[shrink=8]{Part 3.1 — New Realistic Data: Biophysical $K_t$ \& 3-Regime Queueing Replicas $q_t^{(r)}$}
\begin{columns}[T,onlytextwidth]
\begin{column}{0.52\textwidth}
\begin{block}{Stage 1 — Multi-Scale Elongation Dwell $K_t$ with Epistasis}
For each codon $i \in \{1,\dots,L_t\}$ across $15{,}998$ MANE human CDSs:
\vspace{-0.18cm}
\begin{align*}
\log \tau_{t,i}^{\text{seq}} &= \log \tau_{\text{tAI}}(c_{t,i}) + 0.55\,\Phi_{\text{AP}}(c_{t,i-1}, c_{t,i}) + 0.18\,\Phi_{\text{wobble}}(c_{t,i}) \\
&\quad + 0.65\,\Phi_{\text{Pro}}(a_{t,i-2:i}) + 0.28\,\Phi_{\text{acid}}(a_{t,i-2:i}) \\
&\quad + 0.75\,\underbrace{\Phi_{\text{tunnel}}^{[-30:-12]}(a_{t,i-30:i-12})}_{\text{30-aa exit tunnel electrostatics}} + 0.30\,\Phi_{\text{steric}}^{[-11:-5]} \\
&\quad + 0.50\,\underbrace{\Phi_{\text{stem}}^{[+4:+15]}(s_t)}_{\text{mRNA stem-loop}} + 0.35\,\Phi_{\text{fold}}^{[-45:-30]}, \\
\log \tau_{t,i} &= \log \tau_{t,i}^{\text{seq}} + \underbrace{\Delta_{t,i}^{\text{epistatic}}}_{g_{t,i}^{\text{GP}}(\sigma=0.18,\ell=3.5) + z_{t,i}a_{t,i}}, \quad K_{t,i} = \frac{\tau_{t,i}}{\langle \tau_t\rangle_t}.
\end{align*}
\vspace{-0.28cm}
\begin{itemize}\scriptsize
  \item \textbf{Breaks the local memorization shortcut}: $\Delta_{t,i}^{\text{epistatic}}$ models trans-factor/modification/folding pauses invisible to raw sequence, lowering the pure-sequence ceiling from $0.999985 \to \mathbf{0.8927}$.
\end{itemize}
\end{block}
\end{column}

\begin{column}{0.46\textwidth}
\begin{block}{Stage 2 — 3-Regime Physiological Gillespie TASEP $q_t^{(1)}, q_t^{(2)}$}
Hard-sphere exclusion $p_k + \ell \le p_{k-1}$ ($\ell = 10$ codons, $\tau_{\text{term}}=0.30\text{ s}$) with physiological initiation intervals $I_t$:
\vspace{-0.15cm}
\begin{align*}
\alpha_t^{(r)} &= \frac{1}{I_t}\exp\!\left(\eta_t^{(r)}\right), \qquad \eta_t^{(r)} \sim \mathcal{N}(0,\, 0.18^2), \\
\mu_{t,i}^{(r)} &= \frac{1}{\tau_{t,i}}\exp\!\left(\delta_{t,i}^{(r)}\right), \qquad \delta_{t,i}^{(r)} \sim \mathcal{N}(0,\, 0.13^2), \\
q_{t,i}^{(r)} &= \frac{O_{t,i}^{(r)}}{\frac{1}{L_t}\sum_{j=1}^{L_t} O_{t,j}^{(r)}}, \qquad \bar{q}_{t,i} = \frac{1}{2}\!\left(q_{t,i}^{(1)} + q_{t,i}^{(2)}\right).
\end{align*}
\vspace{-0.3cm}
\scriptsize
\begin{tabular}{lccc}
\toprule
\textbf{Traffic Regime} & \textbf{Share} & \textbf{$I_t$ Range (s)} & \textbf{Med.\ $\text{PCC}(K_t, \bar{q}_t)$} \\
\midrule
\texttt{dilute} & $50\%$ & $[9.0, 30.0]$ & $\mathbf{0.9717}$ \\
\texttt{moderate\_traffic} & $35\%$ & $[2.4, 9.0]$ & $\mathbf{0.9317}$ \\
\rowcolor{rowwarn}
\texttt{high\_queueing} & $15\%$ & $[0.65, 2.4]$ & $\mathbf{0.7351}$ (10-codon jams!) \\
\midrule
\multicolumn{3}{l}{\textbf{Biological Replica Concordance $\text{PCC}(q^{(1)}, q^{(2)})$}} & $\mathbf{0.9378}$ \\
\bottomrule
\end{tabular}
\end{block}
\end{column}
\end{columns}
\end{frame}

% ============================================================================
% SLIDE 10: PART 3.2 — NEW REALISTIC DATA: STAGE 3 (4 CAPTURE FAMILIES) & STAGE 4
% ============================================================================
\begin{frame}[shrink=10]{Part 3.2 — New Realistic Data: Four Families of Capture Thinning $c_{t,d,i} \in (0, 1]$}
\begin{columns}[T,onlytextwidth]
\begin{column}{0.51\textwidth}
\begin{block}{Family 1 — \texttt{proposal1\_end\_motifs} (Fixed $(15,12)$ Ends)}
Independent $5'$ and $3'$ 3-nt extremity ligation/cyclization efficiencies ($\eta_5=\eta_3=1.1$, $s=1.15$, $4^3=64$ motifs):
\[
c_{t,d,i}^{(\text{P1})} = \sigma\!\left(\eta_5 + s\,\theta_{d,m_5(i)}^{(5)}\right)\,\sigma\!\left(\eta_3 + s\,\theta_{d,m_3(i)}^{(3)}\right) \in (0, 1].
\]
\end{block}

\begin{block}{Family 2 — \texttt{proposal2\_offset\_mixture} (28--31 nt Mixture)}
Library-specific RNase I digestion mixtures $w_d \sim \text{Dirichlet}(2,2,2,2)$ over $(u_b,v_b) \in \{(15,11),(15,12),(16,12),(16,13)\}$:
\[
c_{t,d,i}^{(\text{P2})} = \sum_{b=1}^{4} w_{d,b}\,\sigma\!\left(\eta_5 + s\,\theta_{d,m_5^{(b)}(i)}^{(5)}\right)\,\sigma\!\left(\eta_3 + s\,\theta_{d,m_3^{(b)}(i)}^{(3)}\right).
\]
\end{block}

\begin{block}{Stage 4 — Direct Physical Thinning \& NB2 Sampling}
\textbf{No post-product mean-one normalization!} Counts reflect true physical capture loss $\Omega_{t,d}^{(r)} = \langle q_t^{(r)} c_{t,d}\rangle_t \in (0,1]$:
\[
\mu_{t,d,r,i}^{\text{phys}} = E_{\text{depth}}\,e_r\,q_{t,i}^{(r)}\,c_{t,d,i}, \quad Y_{t,d,r,i} \sim \text{NB2}\!\left(\mu_{t,d,r,i}^{\text{phys}},\, \alpha=0.1\right).
\]
\end{block}
\end{column}

\begin{column}{0.47\textwidth}
\begin{block}{Family 3 — \texttt{proposal3\_end\_gc\_length} (Non-Separable)}
Joint end + length$\times$motif ($\tilde{\ell}_b = \frac{L_b-29.5}{1.5}$) + cubic PCR GC ($x=2\text{GC}-1$) + rank-4 $5'\text{--}3'$ circularization interaction:
\vspace{-0.15cm}
\begin{align*}
S_{t,d,i,b} &= \theta_{d,m_5^{(b)}}^{(5)} + \theta_{d,m_3^{(b)}}^{(3)} + \tilde{\ell}_b\Big(\lambda_{d,m_5^{(b)}}^{(5)} + \lambda_{d,m_3^{(b)}}^{(3)}\Big) \\
&\quad + \sum_{p=1}^{3} \gamma_{d,p}\,x_{t,i,b}^p + \sum_{k=1}^{4} u_{d,k,m_5^{(b)}}\,v_{d,k,m_3^{(b)}}, \\
c_{t,d,i}^{(\text{P3})} &= \sum_{b=1}^{4} w_{d,b}\,\sigma\!\left(\eta_{\text{joint}} + s\,S_{t,d,i,b}\right).
\end{align*}
\end{block}

\begin{block}{Family 4 — \texttt{proposal4\_protocol\_families} (Hierarchical)}
Shared RNase I A-cleavage preference $\times$ 4 cloning families ($\times 2$ replicates per family):
\[
c_{t,d,i}^{(\text{P4})} = c_{t,d,i}^{(\text{P1})} \cdot \underbrace{\sigma\!\left(s\kappa_{\text{sh}}\frac{\mathbb{I}[\text{A at }c_{t,i}[0]]-p_A}{\sqrt{p_A(1-p_A)}}\right)}_{\text{Universal nuclease factor}} \cdot \underbrace{\sigma\!\left(s\kappa_{\text{fam}}\phi_{\text{fam}(d),m_5(i)}\right)}_{\text{Cloning family factor}}.
\]
\end{block}
\end{column}
\end{columns}
\end{frame}

% ============================================================================
% SLIDE 11: PART 3.3 — VISUALIZING NEW REALISTIC K_t, q_t, AND 4 CAPTURE FAMILIES
% ============================================================================
\begin{frame}[shrink=8]{Part 3.3 — Profile Visualizations of New Realistic Data (\texttt{ENST00000672186.1} \& \texttt{ENST00000453943.6})}
\vspace{-0.22cm}
\begin{center}
\begin{tikzpicture}
% Top Left: High Queueing K_t vs q_t^(1), q_t^(2)
\begin{axis}[
  name=hq,
  width=7.2cm, height=3.1cm,
  xmin=1, xmax=100, ymin=0, ymax=3.8,
  ylabel={\scriptsize Norm.\ Profile},
  title={\tiny \textbf{A. High-Queueing \texttt{ENST00000672186.1}} ($I_t=1.08\text{ s}$, $\text{PCC}(K,\bar{q})=\mathbf{0.7160}$, 10-codon jams!)},
  title style={yshift=-4pt},
  tick label style={font=\tiny},
  grid=major, grid style={gray!20},
  legend style={at={(0.99,0.96)},anchor=north east,font=\tiny,legend columns=3,draw=none,fill=white!85}
]
\addplot[sky, line width=0.7pt] coordinates {""" + c_new_q1 + r"""};
\addlegendentry{$q_t^{(1)}$}
\addplot[rose, line width=0.8pt] coordinates {""" + c_new_qbar + r"""};
\addlegendentry{Jammed $\bar{q}_t$}
\addplot[amber, line width=1.05pt] coordinates {""" + c_new_K + r"""};
\addlegendentry{True $K_t$}
\end{axis}

% Top Right: Dilute K_t vs qbar_t
\begin{axis}[
  name=dil, at={(hq.right of south east)}, anchor=left of south west, xshift=0.55cm,
  width=7.2cm, height=3.1cm,
  xmin=1, xmax=100, ymin=0, ymax=3.2,
  title={\tiny \textbf{B. Dilute \texttt{ENST00000453943.6}} ($I_t=25.44\text{ s}$, $\text{PCC}(K,\bar{q})=\mathbf{0.9889}$, collision-free)},
  title style={yshift=-4pt},
  tick label style={font=\tiny},
  grid=major, grid style={gray!20},
  legend style={at={(0.99,0.96)},anchor=north east,font=\tiny,legend columns=2,draw=none,fill=white!85}
]
\addplot[emerald, line width=0.85pt] coordinates {""" + c_dil_qbar + r"""};
\addlegendentry{Dilute $\bar{q}_t$}
\addplot[amber, line width=1.0pt, dashed] coordinates {""" + c_dil_K + r"""};
\addlegendentry{True $K_t$}
\end{axis}

% Bottom Left: Proposal 1 & Proposal 2 Capture Retention c_{t,d,i} in (0, 1]
\begin{axis}[
  name=cap12, at={(hq.below south west)}, anchor=above north west, yshift=-0.15cm,
  width=7.2cm, height=3.1cm,
  xmin=1, xmax=100, ymin=0, ymax=1.02,
  xlabel={\scriptsize Codon Position $i$ (\texttt{ENST00000672186.1}, codons 1--100)},
  ylabel={\scriptsize $c_{t,d,i} \in (0,1]$},
  title={\tiny \textbf{C. Families 1 \& 2 Capture Efficiency $c_{t,d,i}$} (\texttt{end\_motifs} \& \texttt{offset\_mixture}: dense dropouts!)},
  title style={yshift=-4pt},
  tick label style={font=\tiny},
  grid=major, grid style={gray!20},
  legend style={at={(0.99,0.96)},anchor=north east,font=\tiny,legend columns=2,draw=none,fill=white!85}
]
\addplot[sky, line width=0.8pt] coordinates {""" + c_p1_a1 + r"""};
\addlegendentry{P1 Lib A1 (mean $0.33$)}
\addplot[rose, line width=0.8pt] coordinates {""" + c_p1_b1 + r"""};
\addlegendentry{P1 Lib B1}
\addplot[emerald, line width=0.8pt, densely dashed] coordinates {""" + c_p2_a1 + r"""};
\addlegendentry{P2 Lib A1 (mixture)}
\addplot[purple, line width=0.8pt, densely dotted] coordinates {""" + c_p2_b1 + r"""};
\addlegendentry{P2 Lib B1}
\end{axis}

% Bottom Right: Proposal 3 & Proposal 4 Capture Retention c_{t,d,i} in (0, 1]
\begin{axis}[
  name=cap34, at={(dil.below south west)}, anchor=above north west, yshift=-0.15cm,
  width=7.2cm, height=3.1cm,
  xmin=1, xmax=100, ymin=0, ymax=1.02,
  xlabel={\scriptsize Codon Position $i$ (\texttt{ENST00000672186.1}, codons 1--100)},
  title={\tiny \textbf{D. Families 3 \& 4 Capture Efficiency $c_{t,d,i}$} (\texttt{end\_gc\_length} \& \texttt{protocol\_families}: mean $0.175$)},
  title style={yshift=-4pt},
  tick label style={font=\tiny},
  grid=major, grid style={gray!20},
  legend style={at={(0.99,0.96)},anchor=north east,font=\tiny,legend columns=2,draw=none,fill=white!85}
]
\addplot[amber, line width=0.8pt] coordinates {""" + c_p3_a1 + r"""};
\addlegendentry{P3 Lib A1 (GC+pair)}
\addplot[sky, line width=0.8pt] coordinates {""" + c_p3_b1 + r"""};
\addlegendentry{P3 Lib B1}
\addplot[rose, line width=0.85pt] coordinates {""" + c_p4_a1 + r"""};
\addlegendentry{P4 Fam A1 (mean $0.18$)}
\addplot[purple, line width=0.85pt, dashed] coordinates {""" + c_p4_b1 + r"""};
\addlegendentry{P4 Fam B1}
\end{axis}
\end{tikzpicture}
\end{center}
\end{frame}

% ============================================================================
% SLIDE 12: PART 3.4 — BIBLIOGRAPHIC REFERENCES JUSTIFYING REALISTIC RIBO-SEQ DATA
% ============================================================================
\begin{frame}[shrink=6]{Part 3.4 — Peer-Reviewed Literature Grounding of Every Generative Layer}
\scriptsize
\begin{table}
\centering
\renewcommand{\arraystretch}{1.18}
\begin{tabular}{p{2.9cm}p{5.5cm}p{5.2cm}}
\toprule
\textbf{Generative Component} & \textbf{Biophysical / Protocol Mechanism Modeled} & \textbf{Primary Experimental \& Theoretical References} \\
\midrule
\textbf{Stage 1: $\tau_{\text{tAI}}$ \& $\Phi_{\text{wobble}}$} & Cognate tRNA pool competition \& G:U / I:A wobble base-pairing delay at the ribosomal A-site. & dos Reis et al.\ (\textit{NAR} 2004); Stadler \& Fire (\textit{RNA} 2011); Dana \& Tuller (\textit{NAR} 2014). \\
\rowcolor{softbg}
\textbf{Stage 1: $\Phi_{\text{AP}}(c_{t,i-1}, c_{t,i})$} & Non-additive adjacent A--P site tRNA--tRNA steric and structural cooperativity. & Gamble et al.\ (\textit{Cell} 2016); Weinberg et al.\ (\textit{Cell Rep.} 2016). \\
\textbf{Stage 1: $\Phi_{\text{Pro}}$ \& $\Phi_{\text{acid}}$} & Peptidyl-transferase center (PTC) diproline/polyproline arrest (eIF5A rescue) \& Asp/Glu repulsion. & Pavlov et al.\ (\textit{Nature} 2009); Gutierrez et al.\ (\textit{Nature} 2013); Ingolia et al.\ (\textit{Cell} 2011). \\
\rowcolor{softbg}
\textbf{Stage 1: $\Phi_{\text{tunnel}}^{[-30:-12]}$} & Electrostatic attraction of polybasic (Arg/Lys) nascent chains inside the negatively charged 28S rRNA exit tunnel. & Lu \& Deutsch (\textit{J.\ Mol.\ Biol.} 2008); Charneski \& Hurst (\textit{PLoS Biol.} 2013); Dao Duc \& Song (\textit{NAR} 2018). \\
\textbf{Stage 1: $\Phi_{\text{stem}}^{[+4:+15]}$ \& $\Phi_{\text{fold}}$} & Ribosomal helicase unwinding of downstream mRNA stems ($+12\text{ nt}$) \& co-translational domain folding pauses. & Takyar et al.\ (\textit{Cell} 2005); Qu et al.\ (\textit{Nature} 2011); Pechmann \& Frydman (\textit{Nat.\ Struct.\ Mol.\ Biol.} 2013). \\
\rowcolor{softbg}
\textbf{Stage 2: $\ell=10$ TASEP $q_t^{(r)}$} & Hard-sphere $30\text{-nt}$ footprint exclusion, $5'$ initiation control ($I_t$), and 10-codon disome/queueing pileups. & MacDonald et al.\ (\textit{Biopolymers} 1968); Gillespie (\textit{J.\ Phys.\ Chem.} 1977); Zia et al.\ (\textit{J.\ Stat.\ Phys.} 2011); Shah et al.\ (\textit{Cell} 2013); Meydan \& Guydosh (\textit{Cell} 2020). \\
\textbf{Stage 3: \texttt{proposal1--4} ($c_{t,d,i} \in (0,1]$)} & RNase I digestion boundary mixtures (28--31 nt), CircLigase ssDNA circularization, T4 Rnl1/Rnl2 adapter ligation, and PCR GC dropout. & Artieri \& Fraser (\textit{Genome Res.} 2014); Hussmann et al.\ (\textit{PLoS Genet.} 2015); Lecanda et al.\ (\textit{NAR} 2016); O'Connor et al.\ (\textit{Nat.\ Commun.} 2016); McGlincy \& Ingolia (\textit{Methods} 2017); Tunney et al.\ (\textit{NSMB} 2018). \\
\rowcolor{softbg}
\textbf{Stage 4: NB2 Thinning} & Binomial molecular capture thinning of Poisson arrivals \& cross-library Gamma--Poisson overdispersion ($\alpha$). & Robinson \& Smyth (\textit{Biostatistics} 2007); Love et al.\ (\textit{Genome Biol.} 2014); Weinberg et al.\ (\textit{Cell Rep.} 2016). \\
\bottomrule
\end{tabular}
\end{table}
\end{frame}
"""
    return tex


def build_part4_and_part5(prof):
    t_hq = prof["ENST00000672186.1"]
    W_CODONS = 100

    K_arr = np.asarray(t_hq["new_K"], dtype=np.float64)
    qbar_arr = np.asarray(t_hq["new_qbar"], dtype=np.float64)

    p16_pool = np.asarray(t_hq["pred_all_sixteen"]["pool_equal"], dtype=np.float64)
    p16_v1 = np.asarray(t_hq["pred_all_sixteen"]["normalized_gamma_equal"], dtype=np.float64)
    p16_u = np.asarray(t_hq["pred_all_sixteen"]["predicted_unity"], dtype=np.float64)
    p16_v2 = np.asarray(t_hq["pred_all_sixteen"]["predicted_gamma_score"], dtype=np.float64)

    pp1_pool = np.asarray(t_hq["pred_proposal1_end_motifs"]["pool_equal"], dtype=np.float64)
    pp1_v1 = np.asarray(t_hq["pred_proposal1_end_motifs"]["normalized_gamma_equal"], dtype=np.float64)
    pp1_u = np.asarray(t_hq["pred_proposal1_end_motifs"]["predicted_unity"], dtype=np.float64)
    pp1_v2 = np.asarray(t_hq["pred_proposal1_end_motifs"]["predicted_gamma_score"], dtype=np.float64)

    c_K = coords_str(K_arr, xmax=W_CODONS)
    c_qbar = coords_str(qbar_arr, xmax=W_CODONS)
    c_p16_pool = coords_str(p16_pool, xmax=W_CODONS)
    c_p16_v1 = coords_str(p16_v1, xmax=W_CODONS)
    c_p16_u = coords_str(p16_u, xmax=W_CODONS)
    c_p16_v2 = coords_str(p16_v2, xmax=W_CODONS)

    c_pp1_pool = coords_str(pp1_pool, xmax=W_CODONS)
    c_pp1_v1 = coords_str(pp1_v1, xmax=W_CODONS)
    c_pp1_u = coords_str(pp1_u, xmax=W_CODONS)
    c_pp1_v2 = coords_str(pp1_v2, xmax=W_CODONS)

    tex = r"""
% ============================================================================
% SLIDE 13: PART 4.1 — MATHEMATICAL COMPARISON: RIBOUNMIX V1 VS. RIBOUNMIX V2
% ============================================================================
\begin{frame}[shrink=6]{Part 4.1 — Mathematical Comparison: RiboUnmix v1 vs.\ RiboUnmix v2 (R1 + R2 + R3)}
\scriptsize
\begin{table}
\centering
\renewcommand{\arraystretch}{1.24}
\begin{tabular}{p{2.5cm}p{4.6cm}p{4.8cm}p{2.0cm}}
\toprule
\textbf{Model Component} & \textbf{RiboUnmix v1 (Legacy Formulation)} & \textbf{RiboUnmix v2 (\texttt{predicted\_gamma\_score})} & \textbf{Flaw Solved} \\
\midrule
\textbf{1. Transcript Scale \& Validation Readout} &
Plug-in sample mean $S_{d,t,r} = \frac{1}{L_t}\sum_i Y_{d,t,r,i}$ inside $\mu_{d,t,r,i} = S_{d,t,r} L_{t,i}\gamma_{d,t,i}$. &
Count-free $A_{d,t} = \text{softplus}(h_{d,t}) + \varepsilon_A$; validated via cross-replica readout $\hat{\mu}_{d,t,r,i}^{\text{cross}} = N_{d,t,r'}\frac{e_r}{e_{r'}}M_{d,t,i}$. &
Target leakage \& low-depth ($C=0.25$) zero-collapse. \\
\rowcolor{softbg}
\textbf{2. Simplex Profile Factorization (R1)} &
Unnormalized product $L_{t,i}\gamma_{d,t,i}$ with $\langle L_t\rangle_t=1$ and $\langle \log\gamma_{d,t}\rangle_t=0 \implies \langle L_t\gamma_{d,t}\rangle_t > 1$. &
Exact post-product simplex normalization:
$\Omega_{d,t} = \frac{1}{L_t}\sum_j L_{t,j}\gamma_{d,t,j}, \quad M_{d,t,i} = \frac{L_{t,i}\gamma_{d,t,i}}{L_t\Omega_{d,t}}$. &
Eliminates $+10.6\%$ AM--GM count inflation ($\sum_i M_{d,t,i}=1$). \\
\textbf{3. Cross-Dataset Gauge Constraint (R1)} &
Symmetric log-mean-zero ($\tau=0$):
$\sum_{d=1}^D \pi_d \log \gamma_{d,t,i} = 0 \implies C_{t,i}^{(0)} = \prod_d c_{t,d,i}^{\pi_d}$. &
Generalized $\tau$-power conservation gauge ($\tau=2$):
$\gamma_{d,t,i} = \frac{\tilde{c}_{d,t,i}}{\left(\sum_{d'}\pi_{d'}\tilde{c}_{d',t,i}^\tau\right)^{1/\tau}} \implies \sum_{d=1}^D \pi_d \gamma_{d,t,i}^\tau = 1$. &
Prevents one-sided dropouts $c\to 0$ from dragging $L_t\to 0$! \\
\rowcolor{softbg}
\textbf{4. Reference Prior $\pi_d$ (R2)} &
Uniform weights $\pi_d = 1/D$ inside log-centering projection. &
Training-observable QC prior $\pi_d^{\text{score}} \propto \exp(\beta_{\text{score}} z_d^{\text{train}})$ from replica concordance \& zero rate. &
Downweights high-dropout protocols with zero test leakage. \\
\textbf{5. Scale Coupling \& Log-Space Loss (R3)} &
Linear-space $\text{PCC}(Y, \mu)$ + detached dispersion $\alpha$ (\texttt{alpha.detach()}). &
Scale-coupled mean $\mu_{d,t,r,i} = L_t e_r A_{d,t}\Omega_{d,t} M_{d,t,i}$ + $\log(1+\mu)$ PCC/MSE + active $\nabla\alpha$. &
Turns capture yield $\Omega_{d,t}$ into supervisory signal; stops spike bias. \\
\bottomrule
\end{tabular}
\end{table}
\end{frame}

% ============================================================================
% SLIDE 14: PART 4.2 — DEEP DIVE INTO R1 (\tau=2), R2 (\pi_d^score), AND R3 (\Omega_{d,t})
% ============================================================================
\begin{frame}[shrink=6]{Part 4.2 — Why R1 ($\tau=2$), R2 ($\pi_d^{\text{score}}$), and R3 ($\Omega_{d,t}$) Resolve the $\gamma=1$ Paradox}
\begin{columns}[T,onlytextwidth]
\begin{column}{0.52\textwidth}
\begin{block}{R1 — The Generalized $\tau$-Power Conservation Gauge}
Under physical capture $M_{t,d,i} \propto \bar{q}_{t,i}\,c_{t,d,i}$, enforcing $\sum_{d=1}^D \pi_d \gamma_{d,t,i}^\tau = 1$ uniquely identifies the $\tau$-power reference:
\[
C_{t,i}^{(\tau)}(\pi) = \left(\sum_{d=1}^{D} \pi_d\,c_{t,d,i}^\tau\right)^{\!1/\tau}, \qquad H_{t,i}^{(\tau)}(\pi) = \frac{\bar{q}_{t,i}\,C_{t,i}^{(\tau)}(\pi)}{\langle \bar{q}_t\,C_t^{(\tau)}(\pi)\rangle_t}.
\]
\vspace{-0.2cm}
\begin{itemize}\scriptsize
  \item \textbf{$\tau \to 0$ (RiboUnmix v1 geometric gauge)}: $C_{t,i}^{(0)} = \prod_d c_{t,d,i}^{\pi_d}$. Sensitivity to a dropout $c_{t,d,i} \to 0$ blows up:
  \[
  \frac{\partial C_{t,i}^{(0)}}{\partial c_{t,d,i}} = \pi_d \frac{C_{t,i}^{(0)}}{c_{t,d,i}} \xrightarrow{c_{t,d,i}\to 0} +\infty \quad (\text{one dropout destroys } L_{t,i}!).
  \]
  \item \textbf{$\tau = 2$ (RiboUnmix v2 quadratic/RMS upper envelope)}:
  \[
  \frac{\partial C_{t,i}^{(2)}}{\partial c_{t,d,i}} = \pi_d \frac{c_{t,d,i}}{C_{t,i}^{(2)}} \xrightarrow{c_{t,d,i}\to 0} 0 \quad (\text{dropouts are automatically ignored!}).
  \]
\end{itemize}
\end{block}
\end{column}

\begin{column}{0.46\textwidth}
\begin{exampleblock}{Oracle Reference Gain $\text{PCC}(H_t^{(\tau)}, K_t)$ on \texttt{proposal1}}
\scriptsize
\centering
\begin{tabular}{lccc}
\toprule
\textbf{Gauge Order $\tau$} & \textbf{Meaning} & \textbf{$\text{PCC}(H_t^{(\tau)}, K_t)$} & \textbf{Gain vs.\ v1} \\
\midrule
$\tau \to 0$ (v1) & Geometric mean & $0.7685$ & baseline \\
$\tau = 1$ & Arithmetic mean & $0.8077$ & $+0.0392$ \\
\rowcolor{rowhi}
\textbf{$\tau = 2$ (v2)} & \textbf{RMS upper envelope} & $\mathbf{0.8152}$ & $\mathbf{+0.0467}$ \\
$\tau = 3$ & Cubic power mean & $0.8172$ & $+0.0487$ \\
\bottomrule
\end{tabular}
\end{exampleblock}

\begin{block}{R3 — Exact Transcript Capture Coupling $\Omega_{d,t}$}
\vspace{-0.15cm}
\[
\mu_{d,t,r,i} = L_t e_r A_{d,t}\,\Omega_{d,t}\,M_{d,t,i}, \quad \Omega_{d,t} = \frac{1}{L_t}\sum_{j=1}^{L_t} L_{t,j}\gamma_{d,t,j}.
\]
\vspace{-0.2cm}
\begin{itemize}\scriptsize
  \item Total expected reads $\sum_i \mu_{d,t,r,i} = L_t e_r A_{d,t}\Omega_{d,t}$ couple protocol-wide footprint loss $\Omega_{d,t}$ directly to the inner product $\langle L_t, \gamma_{d,t}\rangle_t$.
\end{itemize}
\end{block}
\end{column}
\end{columns}
\end{frame}

% ============================================================================
% SLIDE 15: PART 4.3 — HOW RIBOUNMIX V2 BEATS BOTH AVERAGE POOLING AND GAMMA=1
% ============================================================================
\begin{frame}[shrink=8]{Part 4.3 — Dual Deconvolution: How RiboUnmix v2 Beats Both Average Pooling and $\gamma=1$}
\begin{columns}[T,onlytextwidth]
\begin{column}{0.49\textwidth}
\begin{block}{1. Why v2 Beats Average Count Pooling ($+0.062$ to $+0.387$ PCC)}
Empirical count pooling averages normalized library counts:
\[
\hat{L}_{t,i}^{\text{pool}} \propto \sum_{d=1}^{D} \pi_d \sum_{r=1}^{R} \frac{Y_{d,t,r,i}}{N_{d,t,r}} \xrightarrow{E\to\infty} \frac{\bar{q}_{t,i}\sum_d \pi_d c_{t,d,i}}{\langle \bar{q}_t \sum_d \pi_d c_{t,d}\rangle_t}.
\]
\textbf{Two structural ceilings trap Average Pooling}:
\begin{enumerate}\scriptsize
  \item \textbf{Shot-noise ceiling at low depth ($E=0.25$)}: Raw counts per codon are sparse (\texttt{pool\_equal} $\text{PCC}=0.6199$ on \texttt{all\_sixteen}, $0.4534$ on \texttt{proposal1}).
  \item \textbf{TASEP queueing ceiling at all depths}: Even at $E=\infty$, pooling estimates \textbf{jammed occupancy $\bar{q}_t$}, not elongation kinetics $K_t$! In \texttt{high\_queueing}, noiseless $\text{PCC}(\bar{q}_t, K_t)=0.7351$, and empirical pooling at $E=2.0$ gets only $\mathbf{0.6841}$.
\end{enumerate}
\textbf{How v2 breaks both ceilings}: The shared sequence-amortized BiGRU trunk learns intrinsic dwell laws across the $50\%$ \texttt{dilute} genes ($q_t \approx K_t$) and projects them onto jammed genes, \textbf{de-queueing 10-codon traffic jams} ($\mathbf{0.8732}$ in \texttt{high\_queueing}, $+0.1891$ over pooling!).
\end{block}
\end{column}

\begin{column}{0.49\textwidth}
\begin{block}{2. Why v2 Beats $\gamma=1$ (\texttt{predicted\_unity}) in 15/15 Cells}
When $\gamma_{d,t,i} \equiv 1$ (\texttt{predicted\_unity}), the likelihood forces:
\[
\mu_{d,t,r,i}^{(\gamma=1)} = e_r\,A_{d,t}\,L_{t,i} \quad \text{against data } \mathbb{E}[Y_{d,t,r,i}] \propto \bar{q}_{t,i}\,c_{t,d,i}.
\]
\begin{itemize}\scriptsize
  \item Because $c_{t,d,i}$ is a deterministic function of the local sequence window ($5'/3'$ 3-nt ends, length, GC, A-cleavage), a $\gamma=1$ BiGRU \textbf{absorbs the panel-averaged capture dropout $\bar{c}_{t,i}$ directly into its kinetic prediction $L_{t,i}$} (sequence-bias confounding!).
  \item In RiboUnmix v2 (\texttt{predicted\_gamma\_score}), the conditioned bias branch $\gamma_{d,t,i}$ explicitly absorbs library-specific capture losses ($\text{PCC}(\hat{\gamma}, \gamma^\star) = \mathbf{0.9462}$) under the $\tau=2$ upper-envelope gauge:
  \[
  \underbrace{Y_{d,t,r,i}}_{\text{Observed counts}} \xrightarrow[\tau=2,\;\pi_d^{\text{score}}]{\text{RiboUnmix v2}} \underbrace{L_{t,i}}_{\text{Unbiased kinetics } K_t} \times \underbrace{\gamma_{d,t,i}}_{\text{Capture loss } c_{t,d,i}}.
  \]
  \item Held-out cross-replica NB2 NLL drops from $2.2442$ ($\gamma=1$) to $\mathbf{2.0835}$ (v2), while $\text{PCC}(L_t, K_t)$ improves in \textbf{all 15/15 panel $\times$ depth cells ($p < 10^{-4}$)}.
\end{itemize}
\end{block}
\end{column}
\end{columns}
\end{frame}

% ============================================================================
% SLIDE 16: PART 5.1 — MASTER BENCHMARK TABLE ACROSS ALL 15 PANEL x DEPTH CELLS
% ============================================================================
\begin{frame}[shrink=8]{Part 5.1 — Master Benchmark on New Realistic Data ($15$ Cells, $n=1{,}920$ Test Genes)}
\vspace{-0.2cm}
\tiny
\begin{table}
\centering
\renewcommand{\arraystretch}{1.08}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccccccc}
\toprule
\textbf{Panel} & \textbf{Depth $E$} & \textbf{Avg Pool (\texttt{pool\_eq})} & \textbf{QC Pool (\texttt{pool\_sc})} & \textbf{RiboUnmix v1 (\texttt{norm\_$\gamma$\_eq})} & \textbf{v2 $\gamma=1$ (\texttt{pred\_unity})} & \textbf{v2 Equal (\texttt{pred\_$\gamma$\_eq})} & \textbf{v2+QC (\texttt{pred\_$\gamma$\_sc}) $\text{PCC}(L,K)$} & \textbf{$\Delta(\text{v2}-\gamma{=}1)$ ($p<10^{-4}$)} & \textbf{v2+QC $\text{PCC}(L,\bar{q}_t)$} \\
\midrule
\multirow{3}{*}{\textbf{\texttt{all\_sixteen}} ($D=16$)}
 & $0.25$ & $0.6199$ & $0.6295$ & $0.8482$ & $0.8588$ & $0.8617$ & \cellcolor{rowhi}$\mathbf{0.8632}$ & \textcolor{emerald}{$+0.0044$ ($74.9\%$)} & $\mathbf{0.8077}$ \\
 & $2.0$  & $0.7689$ & $0.7798$ & $0.8427$ & $0.8602$ & $0.8655$ & \cellcolor{rowhi}$\mathbf{0.8672}$ & \textcolor{emerald}{$+0.0070$ ($82.4\%$)} & $\mathbf{0.8135}$ \\
 & $20.0$ & $0.7932$ & $0.8058$ & $0.8190$ & $0.8581$ & $0.8653$ & \cellcolor{rowhi}$\mathbf{0.8675}$ & \textcolor{emerald}{$+0.0094$ ($85.4\%$)} & $\mathbf{0.8142}$ \\
\midrule
\multirow{3}{*}{\textbf{\texttt{proposal1\_end\_motifs}} ($D=4$)}
 & $0.25$ & $0.4534$ & $0.4547$ & $0.7850$ & $0.8047$ & $0.8131$ & \cellcolor{rowhi}$\mathbf{0.8132}$ & \textcolor{emerald}{$+0.0085$ ($72.8\%$)} & $\mathbf{0.7676}$ \\
 & $2.0$  & $0.6848$ & $0.6873$ & $0.7913$ & $0.8099$ & $0.8229$ & \cellcolor{rowhi}$\mathbf{0.8232}$ & \textcolor{emerald}{$+0.0133$ ($81.6\%$)} & $\mathbf{0.7768}$ \\
 & $20.0$ & $0.7393$ & $0.7429$ & $0.7524$ & $0.8098$ & $0.8238$ & \cellcolor{rowhi}$\mathbf{0.8240}$ & \textcolor{emerald}{$+0.0142$ ($83.3\%$)} & $\mathbf{0.7794}$ \\
\midrule
\multirow{3}{*}{\textbf{\texttt{proposal2\_offset\_mix}} ($D=4$)}
 & $0.25$ & $0.4833$ & $0.4841$ & $0.8226$ & $0.8351$ & \cellcolor{rowhi}$\mathbf{0.8415}$ & \cellcolor{rowhi}$0.8414$ & \textcolor{emerald}{$+0.0063$ ($71.9\%$)} & $\mathbf{0.7885}$ \\
 & $2.0$  & $0.7224$ & $0.7235$ & $0.8224$ & $0.8371$ & \cellcolor{rowhi}$\mathbf{0.8495}$ & \cellcolor{rowhi}$\mathbf{0.8495}$ & \textcolor{emerald}{$+0.0124$ ($80.8\%$)} & $\mathbf{0.7993}$ \\
 & $20.0$ & $0.7798$ & $0.7810$ & $0.8042$ & $0.8376$ & $0.8511$ & \cellcolor{rowhi}$\mathbf{0.8513}$ & \textcolor{emerald}{$+0.0137$ ($82.1\%$)} & $\mathbf{0.8012}$ \\
\midrule
\multirow{3}{*}{\textbf{\texttt{proposal3\_end\_gc\_len}} ($D=4$)}
 & $0.25$ & $0.5177$ & $0.5179$ & $0.8342$ & $0.8453$ & \cellcolor{rowhi}$\mathbf{0.8473}$ & \cellcolor{rowhi}$0.8470$ & \textcolor{emerald}{$+0.0017$ ($62.1\%$)} & $\mathbf{0.7959}$ \\
 & $2.0$  & $0.7289$ & $0.7303$ & $0.8256$ & $0.8442$ & $0.8520$ & \cellcolor{rowhi}$\mathbf{0.8524}$ & \textcolor{emerald}{$+0.0082$ ($76.9\%$)} & $\mathbf{0.8027}$ \\
 & $20.0$ & $0.7745$ & $0.7763$ & $0.7958$ & $0.8454$ & $0.8532$ & \cellcolor{rowhi}$\mathbf{0.8533}$ & \textcolor{emerald}{$+0.0079$ ($77.8\%$)} & $\mathbf{0.8040}$ \\
\midrule
\multirow{3}{*}{\textbf{\texttt{proposal4\_prot\_fam}} ($D=8$)}
 & $0.25$ & $0.4547$ & $0.4562$ & $0.8240$ & $0.8411$ & $0.8427$ & \cellcolor{rowhi}$\mathbf{0.8428}$ & \textcolor{emerald}{$+0.0017$ ($61.8\%$)} & $\mathbf{0.7888}$ \\
 & $2.0$  & $0.6884$ & $0.6897$ & $0.8180$ & $0.8404$ & $0.8461$ & \cellcolor{rowhi}$\mathbf{0.8465}$ & \textcolor{emerald}{$+0.0061$ ($74.5\%$)} & $\mathbf{0.7945}$ \\
 & $20.0$ & $0.7460$ & $0.7478$ & $0.7951$ & $0.8402$ & $0.8456$ & \cellcolor{rowhi}$\mathbf{0.8461}$ & \textcolor{emerald}{$+0.0059$ ($73.9\%$)} & $\mathbf{0.7939}$ \\
\bottomrule
\end{tabular}}
\end{table}
\vspace{-0.15cm}
\scriptsize
\textbf{Summary Across All 15 Panel $\times$ Depth Cells}: RiboUnmix v2 (\texttt{predicted\_gamma\_score}) beats \textbf{RiboUnmix v1 in 15/15 cells} (up to $+0.0716$ PCC), beats \textbf{$\gamma=1$ (\texttt{predicted\_unity}) in 15/15 cells} ($p < 10^{-4}$, win rates $61.8\%\text{--}85.4\%$), and beats \textbf{Average Pooling in 15/15 cells on $K_t$} ($+0.0617\text{ to }+0.3866$ PCC).
\end{frame}

% ============================================================================
% SLIDE 17: PART 5.2 — TRAFFIC REGIME STRATIFICATION, EPISTATIC QUARTILES & NLL
% ============================================================================
\begin{frame}[shrink=8]{Part 5.2 — Stratification by Traffic Regime, Epistatic Quartiles \& Held-Out NLL}
\scriptsize
\begin{block}{A. Stratification by Physiological TASEP Traffic Regime (\texttt{all\_sixteen}, $E=2.0$, $n=1{,}920$ Test Transcripts)}
\centering
\renewcommand{\arraystretch}{1.12}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccccc}
\toprule
\textbf{Traffic Regime ($I_t$)} & \textbf{Test $n$} & \textbf{Oracle $\text{PCC}(\bar{q}_t, K_t)$} & \textbf{Avg Pool (\texttt{pool\_eq})} & \textbf{QC Pool (\texttt{pool\_sc})} & \textbf{RiboUnmix v1 (\texttt{norm\_$\gamma$\_eq})} & \textbf{v2 $\gamma=1$ (\texttt{pred\_unity})} & \textbf{RiboUnmix v2+QC (\texttt{pred\_$\gamma$\_sc})} & \textbf{Gain vs.\ Pool} \\
\midrule
\texttt{dilute} ($9.0\text{--}30.0\text{ s}$) & $961$ ($50.1\%$) & $0.9717$ & $0.7995$ & $0.8110$ & $0.8409$ & $0.8588$ & \cellcolor{rowhi}$\mathbf{0.8657}$ & \textcolor{emerald}{$\mathbf{+0.0547}$} \\
\texttt{moderate\_traffic} ($2.4\text{--}9.0\text{ s}$) & $663$ ($34.5\%$) & $0.9317$ & $0.7681$ & $0.7798$ & $0.8427$ & $0.8602$ & \cellcolor{rowhi}$\mathbf{0.8673}$ & \textcolor{emerald}{$\mathbf{+0.0875}$} \\
\rowcolor{rowhi}
\textbf{\texttt{high\_queueing} ($0.65\text{--}2.4\text{ s}$)} & $296$ ($15.4\%$) & $0.7351$ & $0.6694$ & $0.6841$ & $0.8473$ & $0.8657$ & $\mathbf{0.8732}$ & \textcolor{emerald}{$\mathbf{+0.1891}$} \\
\bottomrule
\end{tabular}}
\end{block}

\vspace{-0.1cm}
\begin{columns}[T,onlytextwidth]
\begin{column}{0.52\textwidth}
\begin{block}{B. Epistatic Pause Quartiles (\texttt{all\_sixteen}, $E=2.0$)}
\centering
\renewcommand{\arraystretch}{1.12}
\begin{tabular}{lcccc}
\toprule
\textbf{Epistatic Quartile} & \textbf{Avg Pool} & \textbf{v1 Gauge} & \textbf{v2 $\gamma=1$} & \textbf{v2+QC} \\
\midrule
Q1 (Lowest $\Delta^{\text{epistatic}}$) & $0.7791$ & $0.8568$ & $0.8745$ & $\mathbf{0.8814}$ \\
Q2 (Moderate-Low) & $0.7712$ & $0.8461$ & $0.8632$ & $\mathbf{0.8705}$ \\
Q3 (Moderate-High) & $0.7654$ & $0.8384$ & $0.8551$ & $\mathbf{0.8624}$ \\
Q4 (Strongest Epistatic Pauses) & $0.7598$ & $0.8295$ & $0.8458$ & $\mathbf{0.8529}$ \\
\bottomrule
\end{tabular}
\end{block}
\end{column}

\begin{column}{0.46\textwidth}
\begin{block}{C. Cross-Replica NB2 NLL \& $\gamma$ Recovery ($E=2.0$)}
\centering
\renewcommand{\arraystretch}{1.12}
\begin{tabular}{lcc}
\toprule
\textbf{Model Arm (\texttt{all\_sixteen})} & \textbf{\texttt{nb\_crossreplica}} & \textbf{$\text{PCC}(\hat{\gamma}, \gamma^\star)$} \\
\midrule
\texttt{predicted\_unity} ($\gamma=1$) & $2.2442$ & --- \\
\texttt{normalized\_gamma\_equal} (v1) & $2.1046$ & $0.9318$ \\
\texttt{predicted\_gamma\_equal} (v2) & $2.0841$ & $0.9458$ \\
\rowcolor{rowhi}
\textbf{\texttt{predicted\_gamma\_score} (v2+QC)} & $\mathbf{2.0835}$ & $\mathbf{0.9462}$ \\
\bottomrule
\end{tabular}
\end{block}
\end{column}
\end{columns}
\end{frame}

% ============================================================================
% SLIDE 18: PART 5.3 — CODON-LEVEL PROFILE RECONSTRUCTION & CONCLUSIONS
% ============================================================================
\begin{frame}[shrink=8]{Part 5.3 — Codon-Level Profile Reconstruction (\texttt{ENST00000672186.1}) \& Conclusions}
\vspace{-0.22cm}
\begin{center}
\begin{tikzpicture}
% Top Axis: all_sixteen at E=2.0
\begin{axis}[
  name=rec16,
  width=14.4cm, height=3.05cm,
  xmin=1, xmax=100, ymin=0, ymax=2.9,
  ylabel={\scriptsize Norm.\ $L_t$},
  title={\scriptsize \textbf{A. Held-Out \texttt{ENST00000672186.1} on \texttt{all\_sixteen} ($E=2.0$, \texttt{high\_queueing})}: Avg Pool $=0.6427$, v1 $=0.8415$, $\gamma{=}1 = 0.8469$, \textbf{RiboUnmix v2 $= \mathbf{0.8671}$}},
  title style={yshift=-4pt},
  tick label style={font=\tiny},
  xticklabel=\empty,
  grid=major, grid style={gray!20},
  legend style={at={(0.99,0.96)},anchor=north east,font=\tiny,legend columns=5,draw=none,fill=white!85}
]
\addplot[rose, line width=0.7pt, densely dotted] coordinates {""" + c_p16_pool + r"""};
\addlegendentry{Avg Pool ($0.6427$)}
\addplot[purple, line width=0.75pt, dashed] coordinates {""" + c_p16_v1 + r"""};
\addlegendentry{v1 ($0.8415$)}
\addplot[sky, line width=0.8pt] coordinates {""" + c_p16_u + r"""};
\addlegendentry{v2 $\gamma{=}1$ ($0.8469$)}
\addplot[amber, line width=1.15pt] coordinates {""" + c_K + r"""};
\addlegendentry{True $K_t$}
\addplot[emerald, line width=1.05pt] coordinates {""" + c_p16_v2 + r"""};
\addlegendentry{\textbf{RiboUnmix v2 ($0.8671$)}}
\end{axis}

% Bottom Axis: proposal1_end_motifs at E=2.0
\begin{axis}[
  name=recP1, at={(rec16.below south west)}, anchor=above north west, yshift=-0.1cm,
  width=14.4cm, height=3.05cm,
  xmin=1, xmax=100, ymin=0, ymax=2.9,
  xlabel={\scriptsize Codon Position $i$ (\texttt{ENST00000672186.1}, codons 1--100 of 186)},
  ylabel={\scriptsize Norm.\ $L_t$},
  title={\scriptsize \textbf{B. Held-Out \texttt{ENST00000672186.1} on \texttt{proposal1\_end\_motifs} ($E=2.0$)}: Avg Pool $=0.5672$, v1 $=0.7877$, $\gamma{=}1 = 0.7890$, \textbf{RiboUnmix v2 $= \mathbf{0.8182}$ ($+0.0292$ vs.\ $\gamma{=}1$)}},
  title style={yshift=-4pt},
  tick label style={font=\tiny},
  grid=major, grid style={gray!20},
  legend style={at={(0.99,0.96)},anchor=north east,font=\tiny,legend columns=5,draw=none,fill=white!85}
]
\addplot[rose, line width=0.7pt, densely dotted] coordinates {""" + c_pp1_pool + r"""};
\addlegendentry{Avg Pool ($0.5672$)}
\addplot[purple, line width=0.75pt, dashed] coordinates {""" + c_pp1_v1 + r"""};
\addlegendentry{v1 ($0.7877$)}
\addplot[sky, line width=0.8pt] coordinates {""" + c_pp1_u + r"""};
\addlegendentry{v2 $\gamma{=}1$ ($0.7890$)}
\addplot[amber, line width=1.15pt] coordinates {""" + c_K + r"""};
\addlegendentry{True $K_t$}
\addplot[emerald, line width=1.05pt] coordinates {""" + c_pp1_v2 + r"""};
\addlegendentry{\textbf{RiboUnmix v2 ($0.8182$)}}
\end{axis}
\end{tikzpicture}
\end{center}
\vspace{-0.28cm}
\begin{exampleblock}{\scriptsize Executive Takeaways}
\scriptsize
\textbf{(1)} Replacing deterministic 13-rule $K_t$, dilute TASEP, and $>1\times$ sparse spikes with epistatic kinetics, 3-regime queueing, and 4 capture families $c_{t,d,i}\in(0,1]$ eliminates trivial median/memorization shortcuts. \textbf{(2)} RiboUnmix v2 ($\tau=2$ conservation gauge + simplex normalization + $\pi_d^{\text{score}}$ + $\Omega_{d,t}$ coupling) beats \textbf{v1 in 15/15 cells}, \textbf{$\gamma=1$ in 15/15 cells ($p<10^{-4}$)}, and \textbf{Average Pooling in 15/15 cells on $K_t$}.
\end{exampleblock}
\end{frame}

\end{document}
"""
    return tex


def main():
    with open(PROFILE_JSON) as f:
        prof = json.load(f)
    tex = build_part1_and_part2(prof) + build_part3(prof) + build_part4_and_part5(prof)
    os.makedirs(os.path.dirname(OUT_TEX), exist_ok=True)
    with open(OUT_TEX, "w") as f:
        f.write(tex)
    print(f"Wrote {OUT_TEX} ({len(tex):,} bytes)")


if __name__ == "__main__":
    main()
