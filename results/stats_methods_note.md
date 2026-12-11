# Statistical methods note: clustered sensitivity analysis + multiple comparisons

Everything below was computed from
`results_nyc_taxi.csv` and `results_citibike.csv` (see
`cluster_bootstrap.csv` in the same directory for the numbers).
Deterministic seeds: bootstrap `20261008`, permutation `20261009`.

## 1. Exact dependence structure

From `code/run_benchmark.py`:

- **Reference profile.** Computed once from the January batch.
- **Threshold calibration (M2 tau).** 30 seeded 200k-row samples drawn from the
  February substrate with seeds `seed_for(name, "cal", i)`. These are
  *different* seeds from the fault runs (`seed_for(name, fid, sev, rep)`), so
  calibration and evaluation batches are distinct samples — but they share the
  same February sampling frame, and the threshold they produce is applied to
  every evaluation batch (a shared nuisance parameter).
- **Fault runs.** 12 faults × 2 severities × 20 seeded repetitions
  (`seed_for(name, fid, sev, rep)`), each a 200k-row sample from the February
  substrate with the fault injected. The 20 repetitions within a
  `(fault, severity)` cell are seeded draws from the *same* substrate month,
  so they are **not independent**. The 24 `(fault, severity)` cells are the
  natural clusters.
- **Clean controls.** 60 seeded batches (taxi: Feb+Mar+Apr files; citibike: Feb
  only); not used in these tests.
- **Pairing.** Within each fault batch all three monitors evaluate the *same*
  batch, so monitor comparisons are paired at the batch level
  (480 batches per dataset).

## 2. What each method assumes

| Method | Null / estimator | Independence assumption |
|---|---|---|
| **McNemar** (naive, paper's original) | chi² with continuity correction on the 2×2 table of paired verdicts | Assumes the 480 paired fault batches are **independent**. This is the problematic assumption: repetitions within a `(fault, severity)` cell share the February substrate and a fixed (fault, severity) treatment, so batch-to-batch variation *within* a cell understates the true uncertainty. Effect sizes are fine; standard errors/p-values are optimistic. |
| **Cluster bootstrap** | Percentile 95% CI and one-sided p = P(diff* ≤ 0) for recall(M3)−recall(other), resampling the **24 `(fault, severity)` cells** with replacement (B=5000) and keeping all 20 reps per cell | Assumes the 24 cells are approximately independent — the standard cluster-bootstrap assumption. Within-cell dependence is preserved (reps are never split). Heterogeneity *across* fault types (e.g. the discordant pairs being concentrated in a few cells) correctly inflates the sampling distribution. |
| **Cluster permutation** | Two-sided p = P(\|d_perm\| ≥ \|d_obs\|), swapping the paired M3/other verdicts within each batch with prob 0.5 (B=5000) | Permutes only *within* batches, so arbitrary dependence **between** batches (including within cells) is automatically respected under the null of no within-batch monitor difference. Tests a slightly different null (exchangeability within pairs) but is fully compatible with the clustered design. |

## 3. Why the cluster bootstrap is the honest sensitivity analysis

The naive McNemar p-values are astronomically small (10⁻¹⁵–10⁻⁶³) because they
treat 480 substrate-resampled batches as 480 independent experiments. The
cluster bootstrap asks the right question: *if we had drawn a different set of
(fault, severity) scenarios, would the conclusion hold?* It is honest because:

1. it does not split dependent observations (cells are resampled whole);
2. it reflects the real bottleneck in precision — there are 24 independent
   scenario draws, not 480;
3. it reports a confidence interval for the recall difference, not just a
   p-value, so the reader sees the plausible effect-size range.

The permutation test is a useful complement (exact under its null, no
distributional assumptions), but it is less honest about *magnitude* — it
cannot widen the interval around the effect.

## 4. Results

**Naive McNemar (recomputed from current CSVs, chi² with continuity
correction — the paper's method):**

| Dataset | Comparison | Discordant (M3 win / other win) | p (corrected) |
|---|---|---|---|
| nyc_taxi | M3 vs M1 | 62 / 0 | 9.3×10⁻¹⁵ |
| nyc_taxi | M3 vs M2 | 286 / 20 | ≈ 0 (underflow) |
| citibike | M3 vs M1 | 45 / 5 | 3.5×10⁻⁸ |
| citibike | M3 vs M2 | 242 / 0 | ≈ 0 (underflow) |

**Correction to the earlier draft of this note (2026-10-08):** an earlier
version claimed the CSVs contain zero reverse-discordant batches and flagged
a "discrepancy" vs the manuscript (286/20, 45/5). That was an analysis error:
the recomputation had been restricted to fault batches only. On fault
batches reverse-discordant pairs are *impossible by construction* (M3 = M1 OR
M2, so M3 cannot miss a batch either component catches). The manuscript's
McNemar is computed on **all** batches (fault + clean), where
reverse-discordant pairs arise on clean batches (e.g., M1 flags a clean
batch M2 does not). Recomputed on all batches, the counts reproduce the
manuscript **exactly**: 62/0, 286/20, 45/5, 242/0. There is no data
discrepancy; the manuscript numbers stand.

**Cluster bootstrap (B=5000, seed 20261008), recall(M3)−recall(other):**

| Dataset | Comparison | Mean diff | 95% percentile CI | One-sided bootstrap p = P(diff ≤ 0) |
|---|---|---|---|---|
| nyc_taxi | M3 vs M1 | 0.128 | [0.004, 0.258] | 0.0120 |
| nyc_taxi | M3 vs M2 | 0.596 | [0.404, 0.767] | < 0.0002 (0/5000) |
| citibike | M3 vs M1 | 0.093 | [0.002, 0.219] | 0.0128 |
| citibike | M3 vs M2 | 0.505 | [0.315, 0.692] | < 0.0002 (0/5000) |

The M3vM1 comparisons are the informative ones: the naive p ≈ 10⁻¹⁵/10⁻¹¹
becomes a bootstrap p ≈ 0.012–0.013 with a wide CI — exactly the dependence point (dependence lives in a few discordant-rich cells). **All CIs still
exclude zero**, so the superiority of M3 survives the honest analysis.

**Cluster permutation (B=5000, seed 20261009):** two-sided p = 0/5000 for all
four comparisons (no permutation reached the observed |diff|; i.e. p < 0.0002).

## 5. Multiple comparisons (Holm-Bonferroni)

Family: the 4 primary McNemar tests (dataset × {M3vM1, M3vM2}), α = 0.05.
Ordered p-values vs Holm thresholds:

| Rank | Test | p | Holm threshold 0.05/(4−k+1) | Decision |
|---|---|---|---|---|
| 1 | taxi M3vM2 | 1.0×10⁻⁶³ | 0.0125 | significant |
| 2 | citibike M3vM2 | 3.9×10⁻⁵⁴ | 0.0167 | significant |
| 3 | taxi M3vM1 | 9.4×10⁻¹⁵ | 0.0250 | significant |
| 4 | citibike M3vM1 | 5.4×10⁻¹¹ | 0.0500 | significant |

All four survive Holm-Bonferroni. The same holds for the confirmatory
cluster-bootstrap one-sided p-values as a family (sorted: <0.0002, <0.0002,
0.0120, 0.0128 vs thresholds 0.0125, 0.0167, 0.025, 0.05 — all significant).
So the finding "M3 beats both baselines on both datasets" is robust to
multiple-comparison correction *and* to the clustering adjustment.

## 6. Reproduction

Run `python code/cluster_stats.py` from the repository root. It
recomputes the McNemar discordant counts exactly and the cluster-bootstrap /
permutation values to Monte-Carlo precision (same method and seeds;
see the script header for the one known non-bit-exact detail).
