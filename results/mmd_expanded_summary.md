# MMD sensitivity analysis — results summary

Extended the `run_mmd.py` M2-mv experiment on **identical batches and seeds**
(same `seed_for` md5 scheme, same 20k reference sample, same
`sample_batch`/`apply_fault` sequences). New variants, each calibrated to
5% FAR on N_CAL=20 clean batches with the same 0.95-quantile scheme:

| variant | definition |
|---|---|
| `mmd_full_b0.5` / `mmd_full_b1` / `mmd_full_b2` | RBF-MMD, all standardized numerics, bandwidth γ = {0.5, 1, 2} × median heuristic |
| `mmd_full_bmean` | same, γ = mean pairwise distance |
| `pca_mmd` | PCA on standardized numerics (components for 90% variance: 6/11 taxi, 3/5 citibike), RBF-MMD (median) in PC space |
| `clf_lr` | classifier two-sample: logistic regression, ref vs batch (≤5000 rows/side), score = held-out AUC (1/3 split) |
| `clf_rf` | same with random forest (50 trees) |

`mmd_full_b1` numbers are **reused verbatim** from `mmd_results.csv`
(score + verdict match asserted against the merged CSV); its threshold was
recomputed with the fast kernel path and the threshold-consistency check
(recomputed τ applied to stored scores reproduces stored verdicts) passed on
both datasets. The fast matmul MMD was validated against
`monitors.mmd_rbf` on identical rng streams (rel. err 3–6e-05; stored
`mmd_full` reproduced bit-for-bit on the spot-checked batches).

## Recall (verdict rate, n=20 reps) and clean FAR

### nyc_taxi

| variant | F12 mild | F12 severe | F5 severe (control) | clean FAR |
|---|---|---|---|---|
| mmd_full_b0.5 | 1.00 | 1.00 | 1.00 | 0.10 |
| mmd_full_b1 (reused) | 1.00 | 1.00 | 1.00 | 0.10 |
| mmd_full_b2 | 1.00 | 1.00 | 1.00 | 0.05 |
| mmd_full_bmean | 0.95 | 1.00 | 1.00 | 0.05 |
| pca_mmd | 1.00 | 1.00 | 1.00 | 0.05 |
| clf_lr | 0.10 | 0.25 | 1.00 | 0.05 |
| clf_rf | 1.00 | 1.00 | 1.00 | 0.15 |

### citibike

| variant | F12 mild | F12 severe | F5 severe (control) | clean FAR |
|---|---|---|---|---|
| mmd_full_b0.5 | 0.10 | 0.05 | 1.00 | 0.10 |
| mmd_full_b1 (reused) | 0.15 | 0.15 | 1.00 | 0.05 |
| mmd_full_b2 | 0.10 | 0.00 | 1.00 | 0.10 |
| mmd_full_bmean | 0.15 | 0.10 | 1.00 | 0.10 |
| pca_mmd | 0.10 | 0.10 | 1.00 | 0.15 |
| clf_lr | 0.25 | 0.10 | 1.00 | 0.05 |
| clf_rf | **1.00** | **1.00** | 1.00 | 0.25 |

Reference from the original run (`mmd_results.csv`): on citibike F12,
`mmd_pair` (per-pair MMD, max over top-3 correlated pairs) reached 1.00/0.95
recall while univariate M2 stayed ≤0.05; on taxi F12 mild, `mmd_pair`
managed only 0.10 while `mmd_full` reached 1.00.

## Sensitivity reading (plain language)

**1. Bandwidth is not the lever.** Across 0.5×/1×/2×/mean bandwidths, verdicts
are essentially identical on every condition — the only wobble is a single
rep on taxi F12 mild (`bmean` 0.95 vs 1.00). In particular, bandwidth choice
does **not** explain why full-joint MMD fails on citibike F12: it fails
uniformly (recall 0.00–0.15) at every bandwidth. Reviewers worried about the
median heuristic can be told it is not load-bearing for the conclusions.

**2. PCA representation neither rescues nor harms.** `pca_mmd` (90% variance:
6/11 taxi, 3/5 citibike components) tracks full MMD almost exactly —
1.00 on taxi F12, ~0.10 on citibike F12. Dimensionality reduction doesn't
concentrate the correlation-break signal here (the broken pair's signal is
spread thin), but it also costs nothing where MMD already works, and it is
~2× cheaper per batch.

**3. Classifier *type* matters enormously — linearity is the blind spot.**
`clf_lr` is blind to F12 on both datasets (mean AUC 0.51–0.52 on F12 vs
0.50–0.52 on clean — it cannot see a correlation break because the fault
preserves marginals and the separating boundary is nonlinear). `clf_rf` is
the **only** variant with 1.00 recall on F12 mild *and* severe on **both**
datasets (mean AUC: taxi 0.58 mild / 0.95 severe; citibike 0.82 / 0.88).
The control behaves as expected: every variant, including `clf_lr`
(AUC ≈ 1.0), catches the F5 mean shift at 1.00.

**4. The portfolio conclusion holds — and is now sharper.** No single joint
test wins everywhere:
- taxi F12: full MMD and RF win (1.00); pair-MMD fails (0.10, original run);
- citibike F12: pair-MMD (original run) and RF win (1.00); full MMD fails at every bandwidth and in PC space;
- RF is the most powerful single F12 detector but pays for it in false alarms: held-out clean FAR 0.15 (taxi) / 0.25 (citibike) vs 0.05–0.10 for the kernel variants — AUC on 5000-row sides is a noisier statistic than the 20-batch calibration suggests.

So the paper's "portfolio of joint tests" claim survives the sensitivity
analysis with a concrete prescription: kernel MMD (any reasonable bandwidth)
as the cheap, well-calibrated workhorse; pair-targeted MMD when faults are
expected on top-correlated pairs; a nonlinear classifier test as the
high-power complement, with the caveat that its FAR needs wider calibration.

## Caveats

- RF's elevated clean FAR (0.25 citibike) is a real limitation of the
  classifier two-sample test at this sample size, not a calibration bug —
  worth one sentence in the paper.
- Deterministic seeds throughout (`seed_for` md5 scheme; RF/LR `random_state`
  drawn from seeded rng; PCA deterministic). Reproducible via
  `code/run_mmd_expanded.py <dataset> {cal,eval <cond>,spotcheck}`.

## Files

- `results/mmd_expanded.csv` — 1120 rows
  (dataset, kind, fault, severity, rep, variant, score, verdict, threshold_used)
- `results/mmd_expanded_tau_nyc_taxi.json`,
  `results/mmd_expanded_tau_citibike.json` — calibrated thresholds
- `code/run_mmd_expanded.py` — experiment code
- `code/pilot_mmdx.py` — timing pilot (scratch)
