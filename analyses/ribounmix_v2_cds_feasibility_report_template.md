# RiboUnmix v2: targeted CDS-only feasibility of kinetic-profile recovery

Status: **{{STATUS}}**. Updated: {{UPDATED}}.

## 1. Decision and scope

The evidence does **not** establish that K recovery is mathematically impossible. It establishes a distinction between predicting K accurately under this simulator and uniquely identifying K from unrestricted shared occupancy/capture factors. The learned-gamma model's L is a reference-defined shared factor, not automatically unbiased biology. Post-processing can improve agreement with K; it cannot identify a missing shared capture component without an additional restriction that excludes competing explanations.

The current strongest numerical finding is that oracle capture correction of the already fitted count profiles gives median K Pearson correlation approximately 0.996. The permitted raw arithmetic readout also improves on the matched gamma = 1 model, but its gain depends on dataset scale. Neither result proves real biological recovery. The training controls below must be interpreted separately from these frozen-prediction diagnostics.

This report uses only all 16 datasets, depth 20, seed 42 from `results/ribounmix_v2_tasep_quality_score_b32_grouped_direct_source_seed42`. Historical predictions, model weights, and source counts were not changed. Verified results are reused from **“RiboUnmix v2: four offline diagnostics of K recovery”**, in `analyses/artifacts/synthetic/ribounmix_v2_offline_diagnostics_20261012/report.md`. Its immutable input snapshot is the authority, not the newer v4 configuration currently elsewhere in the repository. No aggregation or relative-bias sweep was rerun.

The frozen split has 15,364 training, 1,920 validation, and 1,920 test transcripts; the test transcripts correspond to 1,920 distinct genes. All positional normalizations and metrics here use the same interior slice `profile[5:n-6]`. The encoder receives the full CDS. Dropping boundary positions in the metrics does not drop sequence context from the encoder.

### Input contract

The count-trained model receives CDS-derived inputs and categorical dataset IDs; observed counts are targets. The existing 97-dimensional representation consists of nucleotide, codon, and amino-acid one-hot values deterministically derived from the CDS. It does not introduce external annotations. There are no added fragment, protocol, digestion, processing, or engineered technical-feature inputs.

The frozen implementation uses a global constant exposure of 20 in predicted-amplitude mode. The new count control retains this same constant. It carries no transcript-specific or dataset-specific oracle information and is algebraically absorbable into the amplitude head's intercept: `20 * exp(h) = exp(h + log(20))`. It is **not** the oracle row scale used to generate the control data. No K, occupancy, capture factor, or constructed row scale enters count-model forward inputs, loss, or checkpoint selection.

At inference the examined readouts use only predicted L, gamma, amplitude, and frozen reference weights. Oracle capture correction and the supervised K control are explicitly separate diagnostics, not proposed real-data procedures.

## 2. Exact data and model conventions

Let t index transcripts, d the 16 dataset IDs, r the two biological replicas, and i codon positions. Let I_t be the common interior domain. Define

$$
\langle v_t\rangle_t=\frac{1}{|I_t|}\sum_{i\in I_t}v_{ti},
\qquad N_t(v_t)=v_t/\langle v_t\rangle_t.
$$

The brackets average positions **within transcript t**, not transcripts. Mean-one shapes are dimensionless; count means and amplitude are in expected counts per codon.

The saved q_tr are the two normalized finite TASEP trajectories. Their original normalization is on their full source profiles, so their interior means need not be exactly one. They are reused across dataset IDs, not independently regenerated for each capture condition. On the evaluated domain, capture c_td is positive and bounded above by one. The true means are

$$
\lambda_{tdri}=20q_{tri}c_{tdi},\qquad
\bar q_{ti}=\tfrac12(q_{t1i}+q_{t2i}),\qquad
\lambda_{tdi}=\tfrac12\sum_{r=1}^2\lambda_{tdri}=20\bar q_{ti}c_{tdi}.
$$

Counts were sampled using NB2, with variance `mu + 0.1 * mu^2`. Capture changes positional shape and yield; there is no postcapture mean normalization. The existing `run_synthetic_tasep_capture_bias.py` and `Utils/synthetic_capture_features.py` implementations and source hashes were checked. Their technical features are accessed **only for oracle reconstruction and control-data generation**, not as candidate-model inputs.

The frozen v2 prediction is

$$
\widehat\mu_{tdri}=A_{td}L_{ti}\gamma_{tdi},\qquad
\gamma_{tdi}=\exp(g_{tdi}),\qquad
\langle L_t\rangle_t=1,
$$

with a single predicted amplitude A_td shared by the two replicas, and

$$
\sum_d\pi_dg_{tdi}=0,
\qquad \langle g_{td}\rangle_t=0.
$$

The exported calibration log-amplitudes are identical for the two replicas in these predicted-amplitude runs. We reconstruct each replica mean and then average the means; we do not average log-means or use measured test counts. The scale A_td is predicted from pooled CDS encoding and dataset ID. No final mass-conservation normalization is applied to predicted count means.

Equal reference means pi_d = 1/16. Score reference uses the already frozen weights proportional to inverse `quality_rank_score`, computed from training-only observable QC. This convention is verified from the actual campaign, not inferred from the name “score.” Dataset weights in the observation loss remain equal in both fits; reference weighting and loss weighting are different operations.

The frozen count objective is NB-only, fixed dispersion 0.1, with per-position means and transcript-balanced reduction. Correlation losses and gamma regularization are zero. The shared CDS encoder is the existing two-layer bidirectional GRU with 256 hidden units per direction and positive output head. No separate shared technical s branch is introduced here.

## 3. Why gamma = 1 can recover K better than learned-gamma L

This is not a contradiction. The two estimators select different functions of the same observations.

At the positive mean level, suppose the shape branches and free amplitudes could exactly represent the means. Define the reference geometric capture

$$
G_{ti}=\exp\!\left(\sum_d\pi_d\log c_{tdi}\right).
$$

Taking the reference-weighted logarithmic average of the fitted means removes the centered g terms. Position-constant amplitudes disappear after N_t. Therefore the exact reference-defined shared shape would be

$$
L_t^{\rm ref}=N_t(\bar q_tG_t).
$$

This is an exact algebraic statement about a compatible mean factorization, **not a guarantee that the trained constrained neural network reaches it**. The implemented amplitude head is not an arbitrary independent A_td table; finite counts, limited functions, biological-replica differences, and optimization also matter. The historical noiseless-reference results are retained below for this reason.

Gamma removes **relative** capture differences. Centering assigns the reference-common component G_t to L_t. More datasets or more accurate relative gamma do not automatically make G_t constant. Exact reference recovery of K would require `q_bar * G` proportional to K; when occupancy equals K, this reduces to spatially constant G.

With gamma = 1, the model cannot fit each capture distortion separately and must fit one sequence-dependent compromise. For an illustrative Poisson model with free positive amplitudes and mean-one L, differentiating the population likelihood gives

$$
A_{td}=\langle\lambda_{td}\rangle_t,
\qquad
L_t^{\gamma=1}=N_t\!\left(\sum_d w_d\lambda_{td}\right)
=N_t\!\left(\bar q_t\sum_dw_dc_{td}\right).
$$

Here w_d are observation-loss weights. The derivative in L must include its mean-one constraint; minimizing after optimizing A gives this normalized weighted count sum. The actual fixed-dispersion NB2 network is **not** this Poisson closed-form estimator. Its NB score in log-mean is `(mu - y)/(1 + alpha * mu)`, and sequence sharing and restricted amplitudes further change the compromise.

Nevertheless, the mechanism is clear: an arithmetic capture average can be less shape-distorting than a geometric average. Restricting gamma can also reduce variance, while sequence training can denoise the finite biological realizations. None of these mechanisms says gamma = 1 is always better. Its better K metric does not imply a better observation likelihood or a uniquely identified kinetic profile.

A two-position example makes the reference effect concrete. Set `K=q=(0.5,1.5)`, common exposure 2, and valid capture probabilities `c_1=(0.8,0.4)`, `c_2=(0.2,0.6)`. The two generating means are `(0.8,1.2)` and `(0.2,1.8)`. Their arithmetic mean is **exactly K**, while their normalized geometric mean is approximately `(0.427878,1.572122)`. Thus the arithmetic compromise can recover K while a perfectly fitted geometric-reference L does not—even with no noise or fitting error. This is a positive-probability factorization example, not a claim that those two arrays instantiate one of the original simulator's restricted capture mechanisms. It illustrates the reference distinction; it is not an exact closed-form solution of the actual NB neural training problem.

The prior report's verified values are reused unchanged in [reused_comparison_table.csv](reused_comparison_table.csv), including original L, raw arithmetic, shape-balanced arithmetic, geometric, and noiseless reference results:

{{REUSED_TABLE}}

Numbers are medians of per-transcript metrics, not pooled-codon correlations. `source=noiseless` denotes transformations of true means, not a ceiling on sequence-based recovery. A sequence predictor can suppress finite-trajectory variation that is present in those means.

## 4. Diagnostic A: supplying capture after training

For each learned fit and each of the two predefined weight vectors v, we compute

$$
\widehat q_t^{\rm oracle}
=N_t\!\left(\sum_dv_d\frac{\widehat\mu_{td}}{c_{td}}\right),
\qquad
q_t^{\rm oracle,*}
=N_t\!\left(\sum_dv_d\frac{\lambda_{td}}{c_{td}}\right).
$$

The weights are positive and sum to one. Since `lambda_td / c_td = 20 * q_bar_t`, the noiseless control equals N_t(q_bar_t). Maximum absolute residual for the independently reconstructed mean identity: **{{LAMBDA_RESIDUAL}} counts/codon**. Maximum absolute residual between the noiseless oracle shape and N_t(q_bar): **{{ORACLE_RESIDUAL}}**. These are floating-point checks, not approximate biological assumptions.

{{ORACLE_TABLE}}

The near-0.996 K correlation is an **oracle fitted-profile recovery result**. It neither shows that capture can be learned absolutely from counts nor supplies a deployable correction. It is not a performance ceiling. Its approximately 0.960 agreement with finite q_bar, versus approximately 0.996 with K, is consistent with denoising finite-trajectory variation rather than reproducing every occupancy fluctuation. It does not by itself identify a physical kinetic inverse.

The pre-capture discrepancy remains visible: q_bar versus K has PCC 0.961906, Spearman 0.965504, and mean-one RMSE 0.140985. This should not be subtracted as an additive error budget: correlations and normalized RMSE do not decompose that way.

Paired differences below are oracle estimate minus the indicated baseline. Positive correlation changes and negative RMSE changes are improvements. Equal-reference uses uniform v; score-reference uses score v. Both cross-weight cases are also retained in the machine-readable results.

{{PAIRED_TABLE}}

![Recovery of K and finite occupancy](figures/recovery.png)

### Does division fail at low capture?

Before the final transcript normalization, prediction error transforms as

$$
\frac{\widehat\mu_{tdi}}{c_{tdi}}-\frac{\lambda_{tdi}}{c_{tdi}}
=\frac{\widehat\mu_{tdi}-\lambda_{tdi}}{c_{tdi}}.
$$

Squared errors are multiplied by `1/c^2`; this is a genuine conditioning risk. In these fitted predictions, however, c below 0.01 accounts for 1.0475% of the evaluated dataset-positions and approximately 1.38–1.39% of corrected squared error. Corrected RMSE is approximately 3.63–3.70 expected counts/codon in that bin versus approximately 3.12–3.13 for c above 0.5. Small-c positions are somewhat worse, but do not dominate the aggregate squared error here. These strata evaluate per-dataset pre-normalization errors, not the final averaged and normalized q estimate.

![Capture-stratified error](figures/capture_error.png)

See [capture_error_summary.csv](capture_error_summary.csv) and `offline/capture_error_by_bin.parquet` for all bins and counts. No capture threshold was chosen to optimize recovery.

## 5. Diagnostic B: frozen scale and composition sensitivity

Define h_td = N_t(mu_hat_td). The permitted count-free-at-inference readouts are

$$
R_t^{\rm raw}=N_t\!\left(\sum_dv_d\widehat\mu_{td}\right),
\qquad R_t^{\rm shape}=N_t\!\left(\sum_dv_dh_{td}\right).
$$

For the native centering reference, geometric aggregation equals L after normalization because `sum_d pi_d log(gamma_td) = 0`. Thus geometric averaging is not an independent recovery method under that gauge.

Each intervention changes **one** dataset ID at a time, across all 16 possible IDs. The other profiles and reference weights are frozen. Multipliers 0.1, 1, and 10 are controlled diagnostic interventions, never features supplied to a proposed real-data estimator. The normalized predicted shape h_td is held fixed. A change in the raw aggregate is therefore caused solely by count scale, not biology or a change in fitted shape.

Leaving an ID out renormalizes remaining weights. Duplicating an ID gives its identical profile another copy of its original weight before renormalization. Weight-splitting instead divides the original weight between two identical copies. Duplication changes reference composition; splitting does not.

The table reports the median across genes of each gene's **mean over the 16 possible single-ID interventions**. It is not the worst-case perturbation and not an intervention on all 16 datasets simultaneously. Detailed per-ID medians and every per-gene intervention are saved separately. Paired confidence intervals are in `offline/sensitivity_summary.csv`.

{{SENSITIVITY_TABLE}}

The raw readout's average K-PCC loss under a tenfold scale change is about 0.0360 for the equal fit and 0.0312 for the score fit. These losses are larger than the prior paired gains over gamma = 1 (about 0.0026 and 0.0074 respectively). Shape-balanced arithmetic is scale-invariant, but it was weaker on the unperturbed benchmark. Its panel composition is still weight-dependent.

Original **frozen L is exactly unchanged** by every readout intervention, and therefore its K and q_bar metrics are unchanged. This is a property of holding the model outputs fixed, not evidence that retraining would be invariant. Shape-balanced maximum scale-change residual: **{{SHAPE_RESIDUAL}}**. Weight-splitting maximum output residual across both readouts: **{{SPLIT_RESIDUAL}}**. Apparent Spearman changes at machine precision can arise from rank ties; numerical profile equality is the primary invariance check.

![Sensitivity without retraining](figures/sensitivity.png)

A biological K should not be *defined* by how many copies of a dataset appear in a collection. A reference-panel average legitimately changes when its weights change. These interventions distinguish those estimands; they are not independent biological observations. No family/protocol labels are used to perform the interventions.

## 6. Diagnostic C: shared occupancy–capture ambiguity, with explicit limits

Start with q_t = N_t(q_bar_t). A seeded codon table assigns one score z(x) in [-1,1] to each codon, using PCG64 seed 20261013 and sorted codon order. Define a modest positive perturbation from CDS alone:

$$
u_{ti}=\exp(0.15z(X_{ti})),\quad
a_t=\langle q_tu_t\rangle_t,\quad
q'_{ti}=q_{ti}u_{ti}/a_t,\quad
c'_{tdi}=a_tc_{tdi}/u_{ti}.
$$

Then `mean(q_prime)=1`, `q_prime*c_prime_d=q*c_d`, and `c_prime_d/c_prime_e=c_d/c_e` at every evaluated position. For the actual count means, the common exposure in this mean-one interior convention is `E_t = 20 * mean_mask(q_bar_t)`: both factorizations give exactly `E_t*q*c`. This avoids silently equating interior-normalized q with the original full-profile-normalized trajectories.

Measured consequences on all 1,920 test transcripts:

- Median occupancy change RMSE: **{{AMBIGUITY_RMSE}}**; median PCC between q and q-prime: **{{AMBIGUITY_PCC}}**.
- Maximum relative product residual: **{{AMBIGUITY_RELATIVE}}**; maximum relative pairwise capture-ratio residual: **{{AMBIGUITY_RATIO}}**.
- Every transformed occupancy and capture value is positive; minimum transformed capture: **{{POSITIVE_CAPTURE_MIN}}**.
- No additional evaluated interior positions were excluded. The original first-five/last-six exclusion remains in force.
- Maximum transformed capture: **{{CAPTURE_MAX}}**, exceeding one. **{{VIOLATING_GENES}}/1920** transcripts violate the probability bound, at **{{VIOLATING_POSITIONS}}** evaluated dataset-positions.

![Same means with different occupancy](figures/ambiguity.png)

This establishes ambiguity in an unrestricted positive **occupancy/capture** decomposition. It does **not** construct a different physically valid kinetic K, establish invertibility of TASEP, or prove that the transformed captures belong to the generator's restricted capture family. The probability constraint alone excludes the transformation on 887 transcripts. On the remaining 1,033 transcripts, satisfying positivity and the upper bound is still insufficient to establish membership in the specific sigmoid/motif/mixture family. Boundary behavior and off-cohort predictions are not verified by this interior construction.

The upper probability bound is not, by itself, a general cure for this ambiguity. On the audited finite interior cohort, the original maximum c is below 0.975. For `u=exp(epsilon*z)` with `|z|<=1`, the weighted mean a lies between the minimum and maximum u, hence `c_prime <= c_max * exp(2*epsilon)`. For example, epsilon = 0.005 guarantees `c_prime < 0.985` throughout that cohort while retaining a nonconstant perturbation. This is an analytic small-perturbation bound, not a replacement for the predefined 0.15 diagnostic or a claim of original capture-family membership. The latter remains the substantive missing restriction.

The transformed factors also need not satisfy the model's gamma-centering convention. Imposing that convention selects a representative of the ambiguity; it does not supply evidence that the representative is unbiased biology.

To exclude this competing explanation, one would need restrictions on the joint sequence-to-occupancy and sequence-to-capture function classes, plus scale conventions. For a linear illustration, biological and shared-technical subspaces must have trivial intersection after constant gauges are removed; full rank of each subspace separately is not sufficient. Flexible CDS encoders can share the same codon/context functions, so separate branches alone do not establish that condition.

## 7. The two training controls

{{CONTROL_STATUS}}

{{CONTROL_TABLE}}

Both controls use the original cohort, full-CDS shared encoder capacity, logical batches of 32 unique transcripts, the same interior masks, and one predefined configuration. Execution chunks cap unique padded tokens at 16,000 and groups at 16; gradients accumulate across chunks before one logical-batch update. The count control retains all 16 datasets and both replicas for each transcript. These execution limits do not shrink the logical batch or crop a CDS.

The maximum is 150 epochs, validation early-stopping patience 25, and a four-hour accumulated training-time cap per control. The existing learning rates, scheduler, gradient clipping, and weight-decay conventions are retained. CUDA uses BF16 mixed precision with existing recurrent precision safeguards. Numerical results are not claimed bitwise reproducible. The controls were interrupted by a lost execution session and resumed from saved optimizer, scheduler, early-stopping, and Timer states. Their saved checkpoints were archived before continuation. The dropout RNG stream is reseeded on resume, so this is not bitwise identical to uninterrupted training; it remains the same two fits, not a hyperparameter or seed search. The CSV logger restarted its scalar file on the first continuation; available exact preinterruption validation values were recovered from captured output into `controls/preinterruption_validation_recovered.csv`, but the initial complete scalar history is not intact. Subsequent resumes archive the logs as well. This does not alter historical campaign logs or the checkpoint-selection state.

### Control 1: supervised sequence-to-K

The existing shared encoder/head predicts positive mean-one L and minimizes the equally transcript-weighted interior MSE between L_t and N_t(K_t). K is used only as a training/validation label in this explicitly supervised exception. Validation K MSE selects the checkpoint; test K is never used for selection.

This checks capacity and optimization for the particular synthetic rule, not identification from counts. The saved K metadata describes a deterministic local kinetic profile with a P-site/A-site offset; archived documentation describes codon dwell and contextual rules. **The original external RiboArt K-generator implementation is not present in this checkout and has not been inspected.** Consequently, the exact programmed K rule is not fully source-verified. A simple deterministic sequence rule could make this supervised task easy, so successful prediction is not a universal ceiling or proof about real kinetics.

### Control 2: no positional capture, matched expected totals

For each transcript, dataset, and replica, the new means are

$$
\lambda^{\rm unb}_{tdri}
=\langle\lambda^{\rm original}_{tdr}\rangle_t
\frac{q_{tri}}{\langle q_{tr}\rangle_t}.
$$

Thus the expected count budget is preserved on I_t while capture's positional distortion is removed. All 19,204 transcripts and 614,528 transcript–dataset–replica rows were generated separately. Maximum relative budget residual is `8.66e-15`. The generator draws fresh **integer** NB2 counts at dispersion 0.1; it does not divide observed counts by capture.

The RNG scheme uses the existing `stable_seed` SHA256 addressing and PCG64 sampler, keyed by base seed 20261013, study ID, control name, transcript ID, dataset ID, and replica index. All 614,528 addresses were checked unique. Counts are in `controls_data/unbiased_counts.parquet`; construction quantities are segregated in `controls_data/generation_audit.parquet`. Only new counts and CDS/IDs enter training. The primary count model never receives those construction quantities.

The existing gamma = 1 v2 model minimizes the original NB-only objective, and validation NB selects its checkpoint. Its predicted A_td remains shared across replicas, although finite-trajectory realized shapes and matched replica totals can differ. Therefore this control removes positional capture but not every modeling mismatch. It does not make the noisy occupancy identical to K.

### Joint interpretation, not a premature conclusion

- Poor supervised recovery would implicate capacity, optimization, implementation, or the finite budget.
- Good supervised recovery but poor unbiased-count recovery would implicate the observation objective, predicted scale, finite occupancy/kinetic relationship, or residual optimization; those explanations are not individually separated by this pair of controls.
- Strong unbiased-count recovery with weak biased-data recovery would implicate capture separation/reference selection within this simulator.
- A timer-limited run without a plateau is inconclusive about a performance limit; its best validation-selected score remains a bounded result.

No final conclusion for an unfinished control should be inferred from its latest validation loss.

## 8. Can post-processing reach further?

Yes, it can improve the estimator without changing training. The verified raw readout already beats gamma = 1 in median K PCC: equal 0.928723, score 0.933906, versus 0.925883 for gamma = 1. It uses no measured test counts. But it should currently be called a **predicted-profile consensus**, not recovered intrinsic kinetics.

Its relation to L is exact:

$$
R_t^{\rm raw}=N_t\!\left(L_t\sum_dv_dA_{td}\gamma_{td}\right).
$$

Thus gamma contains useful relative structure that can change the readout; relative-only does not mean useless. Conversely, the weighted geometric readout collapses back to L, so geometric pooling cannot remove the shared component selected by that same gauge.

The information boundary is equally exact. If two admissible biological/capture explanations give the same distribution of CDS and observed counts, a training algorithm and deterministic post-processor cannot systematically choose the correct explanation in both worlds. More elaborate functions of L, gamma, and A cannot manufacture the missing distinction. This statement is conditional on both explanations belonging to the admissible model class; Diagnostic C does not prove that for every physical simulator restriction.

Three CDS-only research directions remain meaningful, without adding excluded inputs:

1. **Stable consensus as an explicitly limited estimand.** Freeze scale conventions and dataset weights. Compare predeclared raw and shape-balanced readouts on fresh genes and shifted yield/capture conditions. Stability and fidelity are separate criteria; shape-balanced averaging is exactly scale-invariant but was worse here. A post-hoc mixture selected using current test K is not an independently validated or purely count-trained biological estimator.
2. **A restricted count-trained factorization.** Specify which sequence functions are allowed to represent biology versus dataset deviations, or explicitly assume the reference-average log-capture is spatially constant. Such restrictions may identify a shared shape but can be false. Generic flexibility, low rank, more dataset IDs, or quality scores alone do not justify them. Proposals must be tested for shared-bias counterexamples that remain inside the proposed restricted class.
3. **A validated kinetic stage only if justified.** First establish a stable occupancy estimator. A subsequent occupancy-to-K map needs a verified forward model, sufficient nuisance information, and an identifiability check. No validated kinetic inverse routine was found in the searched repository implementation, so this stage remains unresolved. A high q_bar–K correlation is not an inversion proof.

There is also a precise hypothesis behind more ambitious post-processing: relative capture variation might constrain shared attenuation *within a restricted nonlinear capture family*. For example, a known saturating response with a low-dimensional set of dataset-ID-conditioned parameters can impose more constraints than unrestricted multiplicative factors. A CDS-only contextual network could parameterize such a family without engineered technical channels. But bounding a head by a sigmoid alone is not an identification proof, and the present oracle gain does not validate any such family. Before training another model, the decisive theoretical check would be whether two distinct biological profiles and admissible family parameters can reproduce the same positive mean array after all scale gauges are removed. This is an untested research route, not an implemented solution or a claim that current relative gamma uniquely predicts common capture.

Selecting a post-processing rule by held-out count likelihood tests count prediction, not whether its shared component is true biology. Likewise, an accurate synthetic-K regression calibration would add supervised simulator assumptions; it is not automatically a permissible real-data learning procedure. These are the boundaries the next experiment must target, rather than another broad architecture sweep.

## 9. Uncertainty, provenance, and validation limits

PCC is Pearson correlation of interior profiles. Spearman uses average ranks for ties. Shape RMSE is `sqrt(mean((N(pred)-N(target))^2))` on the same interior. Undefined metrics are retained as NaN with valid/undefined counts; they are not replaced by zeros. Every per-transcript value is retained in Parquet, including paired differences.

Confidence intervals use 1,000 paired gene-bootstrap resamples with PCG64 seed 42 and the existing ascending transcript-ID ordering, one transcript per gene. The actual resample indices and declared gene ordering are saved in `offline/bootstrap_indices.npy` and `offline/bootstrap_gene_order.csv`. These intervals exclude training-seed uncertainty, simulator-realization uncertainty, and uncertainty from selecting an estimator after looking at this cohort. Correlation differences are calculated per gene before summarizing; a difference of two medians is not a paired median difference.

The current test cohort has already been used for retrospective diagnosis. Confirmation requires untouched genes and independent simulator/count realizations, with predeclared readouts, under changed capture strengths/common components and yield distributions. Those are synthetic evaluation conditions, not candidate-model metadata. Real-data claims additionally remain conditional on whether the simulator's biology and measurement mechanisms are adequate.

Independent numerical checks use a fixed ten-gene subset per learned arm, reconstructed via the product `A * L * gamma` instead of the log-domain path. The largest independent oracle metric difference was `6.67e-9`. The transformed expected-count residual was `1.42e-14`. Source hashes, old-output hashes, all budget rows, the bootstrap order/indices, and positive support were checked. Five targeted unit tests passed using the existing unittest-compatible test file. The optional pytest package was unavailable; nothing was installed. The first offline attempt failed on an absent unity aggregation label and is preserved in `offline_incomplete_attempt1`; corrected analysis was rerun only for the new diagnostics, with gamma = 1 taken from its existing L metrics.

The computation-audit skill guided provenance, independent identities, and finite-range/non-claim reporting. The mathematical proofreading skill is used only to check the report's notation and equations, not to certify universal identifiability.

## 10. Decision table

| Question | Strongest supported answer | Remaining gap |
| --- | --- | --- |
| Can the CDS architecture represent synthetic K accurately? | {{SUPERVISED_DECISION}} | Exact external K-generator code is missing; one fitted control cannot establish universal capacity. |
| Can it recover K from counts without positional capture? | {{COUNTS_DECISION}} | Predicted scale, finite replicas, single seed and budget remain. |
| How much error remains after oracle correction? | Median K shape RMSE about 0.0456–0.0475, PCC about 0.9955–0.9959; finite-q_bar RMSE about 0.1435–0.1442. | True capture was supplied; not deployable and not a ceiling. |
| Is the promising deployable readout scale/multiplicity-sensitive? | Yes. Raw arithmetic improves unperturbed K scores but changes substantially under scalar interventions; both arithmetic readouts change with added panel weight. | Retraining robustness was not tested. Identical-copy weight splitting is invariant. |
| What ambiguity remains with CDS and counts only? | Shared positive occupancy/capture functions can trade off while preserving means and ratios. | A physical alternative K and membership in the restricted capture family have not been established. |
| What next step is justified? | {{NEXT_DECISION}} | Better fitting is implicated only if controls support it; a kinetic inverse is not yet validated. |

## 11. Reproduction and artifacts

Run from the repository root with the existing virtual environment. The original generation and offline commands intentionally require fresh output subdirectories to prevent silent overwrite. Do not rerun them into the completed directory.

```bash
# Original commands already executed:
.venv/bin/python analyses/run_ribounmix_v2_feasibility_controls.py prepare
.venv/bin/python analyses/run_ribounmix_v2_feasibility_controls.py supervised_K
.venv/bin/python analyses/run_ribounmix_v2_feasibility_controls.py unbiased_counts
.venv/bin/python analyses/analyze_ribounmix_v2_cds_feasibility.py offline
.venv/bin/python analyses/verify_ribounmix_v2_cds_feasibility.py
PYTHONPATH=. .venv/bin/python Tests/test_ribounmix_v2_cds_feasibility.py

# Resume only the same unfinished fits, if stopped:
.venv/bin/python analyses/run_ribounmix_v2_feasibility_controls.py supervised_K --resume
.venv/bin/python analyses/run_ribounmix_v2_feasibility_controls.py unbiased_counts --resume

# Report unfinished status without reading interim test predictions:
.venv/bin/python analyses/report_ribounmix_v2_cds_feasibility.py --allow-pending
# After BOTH training_summary.json files exist, final evaluation/report:
.venv/bin/python analyses/report_ribounmix_v2_cds_feasibility.py
```

Design: `config/experiment_designs/ribounmix_v2_cds_feasibility.yaml`. Source scripts are under `analyses/`. New outputs are under `analyses/artifacts/synthetic/ribounmix_v2_cds_feasibility_20261013/`. The detailed input/output hashes are in `offline/provenance.json`, with independent checks in [verification.json](verification.json) and report-stage hashes in [reporting_manifest.json](reporting_manifest.json). Control configurations, checkpoints, and summaries are separate from historical campaign artifacts. The report-stage manifest is a legacy version-1 provenance record; its validation does not establish machine-enforced input freshness or certify a theorem.
