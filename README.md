# Fail Loud, Fail Early: a fault-injection benchmark for data-quality monitors

Benchmark code, per-batch results, and reproduction instructions for the
paper:

> Shahzeb Ali, Haroon Mahmood, Areesha Rizwan, and Maryam Abid.
> "Fail Loud, Fail Early: A Fault-Injection Benchmark for Drift-Aware
> Data Quality Monitoring in Batch Pipelines."
> 8th International Conference on Advancements in Computational
> Sciences (ICACS'27), University of Lahore, Pakistan, February 2-3, 2027.

**Repository:** <https://github.com/Shahzeb-DataEngineer/fail-loud-fail-early>

## What this benchmark is

Three real-world, time-partitioned tabular datasets are treated as batch
pipeline feeds. A reference batch (the first month) defines a reference
profile; later batches are either clean controls or carry one injected
pipeline fault. Three monitors judge every batch:

- **M1, rule-based:** seven reference-derived checks in the style of dbt /
  Great Expectations tests (schema, null rate, duplicates, range,
  accepted values, volume, timeliness).
- **M2, statistical:** per-column two-sample drift tests (KS for numerics,
  total variation for categoricals, hour/day-of-week distances for
  timestamps); batch score is the maximum per-column drift, compared
  against a threshold calibrated for a 5% false-alarm target on held-out
  clean batches.
- **M3, hybrid:** M1's hard gates OR M2's drift signal.

The fault library (`code/faults.py`) has twelve operators, each at mild
and severe severity:

| ID | Fault | ID | Fault |
|----|-------|----|-------|
| F1 | column dropped | F7 | null burst |
| F2 | column added | F8 | duplicate burst |
| F3 | column renamed | F9 | stale timestamps (shifted back 7 / 30 days) |
| F4 | column type changed | F10 | volume drop |
| F5 | mean shift (numeric) | F11 | variance inflation |
| F6 | new category level | F12 | correlation break (marginals preserved) |

Main design, per dataset: 12 faults x 2 severities x 20 seeded
repetitions = 480 fault batches, plus 60 clean control batches; every
batch is scored by all three monitors (1,620 rows per dataset in
`results/results_<dataset>.csv`). Evaluated batches are seeded
200,000-row samples, except Online Retail, whose monthly batches
(~37-40k rows) are used whole. All sampling and fault injection use
deterministic seeds (`seed_for` in the runner scripts: first 8 hex digits
of the MD5 of the pipe-joined seed parts), so reruns on the same input
files reproduce the released verdicts and scores.

Side experiments, also released per-batch:

- **Real-tool baseline:** Great Expectations 1.24.0 with a suite mirroring
  M1's checks, run on 380 paired batches (`results/gx_results.csv`,
  `results/gx_summary.md`).
- **Multivariate drift:** MMD and classifier two-sample variants aimed at
  the F12 correlation-break fault (`results/mmd_results.csv`,
  `results/mmd_expanded.csv`, `results/mmd_expanded_summary.md`).
- **Detection latency:** streaming replay, 6 clean batches then a
  persistent fault (`results/latency_results.csv`).
- **Cluster-level statistics:** McNemar, cluster bootstrap over the 24
  (fault, severity) cells, and a within-batch permutation test
  (`results/cluster_bootstrap.csv`, `results/stats_methods_note.md`,
  recomputable with `code/cluster_stats.py`).

Headline numbers are in `results/results_summary.md`.

## Datasets (not redistributed)

Raw data is **not** in this repository: it is third-party public data,
about 1.7 GB extracted. `data/README.md` gives the exact download
commands and the expected file layout. Summary:

| Dataset key | Source | Reference | Fault substrate | Clean controls |
|-------------|--------|-----------|-----------------|----------------|
| `nyc_taxi` | NYC TLC Yellow Taxi trip records, Jan-Apr 2024 (parquet) | 2024-01 | 2024-02 | 2024-02, 03, 04 |
| `citibike` | Citi Bike trip history, Jan-Feb 2024 (CSV) | 2024-01 | 2024-02 | 2024-02 |
| `online_retail` | UCI Machine Learning Repository dataset 352, "Online Retail" (CC BY 4.0; DOI 10.24432/C5BW33; donor Dr Daqing Chen) | 2011-05 | 2011-06 | 2011-06, 2011-07 |

Download pointers (full commands in `data/README.md`):

- NYC TLC: <https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page>
  (files served from `https://d37ci6vzurychx.cloudfront.net/trip-data/`)
- Citi Bike: <https://citibikenyc.com/system-data>
  (files served from `https://s3.amazonaws.com/tripdata/`)
- Online Retail: <https://archive.ics.uci.edu/dataset/352/online+retail>
  (monthly partitions are built locally by `code/build_retail.py`;
  provenance and column mapping in `results/retail_provenance.md`)

Please respect each source's terms when downloading and reusing the data;
the license below covers only this repository's own code and result
files, not the datasets.

## How to run

Python 3.12.3 was used for the released results. From the repository
root:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r code/requirements.txt
# download the datasets into data/ following data/README.md, then:
python code/build_retail.py        # builds the Online Retail partitions
cd code
python 00_profile_check.py         # sampling-fidelity sanity checks
python run_benchmark.py            # main benchmark, taxi + Citi Bike
python run_benchmark_retail.py     # main benchmark, Online Retail
python run_mmd.py                  # multivariate (MMD-full / MMD-pair)
python run_mmd_expanded.py nyc_taxi cal
python run_mmd_expanded.py nyc_taxi eval clean   # also f12m, f12s, f5s
python run_mmd_expanded.py citibike cal
python run_mmd_expanded.py citibike eval clean   # also f12m, f12s, f5s
python run_latency.py              # streaming-replay latency
python make_figures.py             # original figures + summary
python make_figures_rev.py         # three-dataset figures + summary
cd ..
python code/cluster_stats.py       # recompute cluster-level statistics
```

Notes:

- Scripts resolve `data/`, `results/`, and `figures/` relative to
  `code/`, so run the experiment scripts from inside `code/` as shown
  (`cluster_stats.py` and `build_retail.py` work from anywhere).
- **Append behaviour:** `run_gx_shard.py` and `run_mmd_expanded.py`
  append to their result CSVs, and `run_benchmark.py` appends to
  `results/benchmark_log.txt`. To regenerate a result file from scratch,
  move the released copy aside first or the rerun will duplicate rows.
  `run_benchmark.py`, `run_benchmark_retail.py`, `run_mmd.py`, and
  `run_latency.py` overwrite their CSVs.
- `make_figures_rev.py` writes `results/results_summary_rev.md` and
  `results/per_fault_table.tex`; the released `results/results_summary.md`
  is that summary under a shorter name. Figures go to `figures/`
  (created on import; not shipped, they are in the paper).
- Approximate runtimes on the original machine (2-vCPU AMD EPYC 9D64,
  7.7 GiB RAM): main benchmark and MMD runs are tens of minutes each;
  peak per-batch memory was 0.9-1.2 GB. `runtime_s` values in the result
  files are from that machine and are not portable.

### Great Expectations baseline (separate environment)

The GX baseline was run in its own venv. Create one, install
`code/requirements-gx.txt`, then from `code/`:

```bash
python build_gx_profiles.py nyc_taxi    # writes results/gx_profile_nyc_taxi.pkl
python build_gx_profiles.py citibike    # writes results/gx_profile_citibike.pkl
python run_gx_shard.py nyc_taxi fault F1        # per fault; optional severity arg
python run_gx_shard.py nyc_taxi clean
python run_gx_shard.py citibike fault F1        # ... F2-F8, F10
python run_gx_shard.py citibike clean
```

The released `gx_results.csv` covers faults F1-F8 and F10 (both
severities, 10 reps) plus 10 clean controls, per dataset: 380 batches.
The profile pickles are regenerated by `build_gx_profiles.py` and are
not shipped.

## File guide

```
code/
  common.py               dataset configs, loading, sampling, reference profile
  faults.py               the 12 fault operators (F1-F12) x 2 severities
  monitors.py             M1 rules, M2 drift, M3 hybrid, MMD helper
  run_benchmark.py        main benchmark (nyc_taxi, citibike)
  run_benchmark_retail.py main benchmark (online_retail)
  run_mmd.py              MMD-full / MMD-pair vs univariate M2
  run_mmd_expanded.py     MMD bandwidth / PCA / classifier sensitivity
  run_latency.py          streaming-replay detection latency
  gx_baseline.py          Great Expectations suite mirroring M1
  build_gx_profiles.py    build GX reference profiles (pickles)
  run_gx_shard.py         run one GX shard, appends to gx_results.csv
  build_retail.py         build Online Retail monthly partitions
  00_profile_check.py     sampling-fidelity sanity checks
  make_figures.py         analysis, statistics, figures (original)
  make_figures_rev.py     analysis, statistics, figures (three datasets)
  cluster_stats.py        recompute McNemar / cluster bootstrap / permutation
  requirements.txt        pinned dependencies (main environment)
  requirements-gx.txt     pinned dependencies (GX environment)
data/
  README.md               dataset download commands and expected layout
results/                  per-batch verdict/score files + summaries (below)
MANIFEST.md               every shipped file with size and row count
```

## Results files and data dictionary

All verdicts are `1` = flagged as fault, `0` = passed as clean. Ground
truth is `kind`: `fault` batches carry the named fault, `clean` batches
are unmodified controls, so recall is the mean verdict over fault rows
and the false-alarm rate (FAR) is the mean verdict over clean rows.
Repetitions within a (fault, severity) cell are seeded resamples of the
same substrate month and are **not** independent; the 24 cells per
dataset are the natural clusters for resampling statistics (see
`results/stats_methods_note.md`).

### `results/results_nyc_taxi.csv`, `results_citibike.csv`, `results_online_retail.csv`

One row per (batch, monitor): 540 batches x 3 monitors = 1,620 rows each
(480 fault + 60 clean batches).

| Column | Meaning |
|--------|---------|
| `dataset` | `nyc_taxi`, `citibike`, or `online_retail` |
| `kind` | `fault` (fault injected) or `clean` (control) |
| `fault` | `F1`-`F12`, or `none` for clean batches |
| `severity` | `mild` or `severe`; `-` for clean batches |
| `rep` | repetition index. Fault batches: 0-19 within each (fault, severity) cell. Clean batches: 0-59 across clean months in file order (taxi: 0-19 Feb, 20-39 Mar, 40-59 Apr; Citi Bike: 0-59 Feb; retail: 0-29 Jun, 30-59 Jul) |
| `monitor` | `M1` rules, `M2` statistical, `M3` hybrid. The three rows sharing (dataset, kind, fault, severity, rep) are the same batch |
| `verdict` | 1 = flagged, 0 = passed |
| `score` | M1: fraction of its 7 checks that failed (0, 1/7, 2/7, ...). M2: maximum per-column drift in [0, 1]; verdict is score > tau, tau calibrated per dataset (see paper / `run_benchmark.py`). M3: max(M1 score, M2 score); verdict is M1 OR M2 |
| `runtime_s` | wall-clock seconds for that monitor on that batch, original machine |
| `detail` | M1: `;`-joined failed check names (empty if none). M2: top-3 drifted columns, comma-joined. M3: `gates:<failed checks>\|drift:<top-3 columns>` |
| `affected` | column(s) the fault operator touched, comma-joined; `<rows>` for row-level faults (F8, F10); empty for clean batches |

To recompute cluster-level statistics: pivot on
(kind, fault, severity, rep) x monitor, or run `code/cluster_stats.py`.

### `results/gx_results.csv` (380 rows)

One row per batch evaluated by both real Great Expectations and M1 on the
identical in-memory batch: faults F1-F8, F10 x 2 severities x 10 reps x
2 datasets, plus 10 clean controls per dataset (taxi clean reps 0-9 =
Feb x4, Mar x3, Apr x3; Citi Bike clean reps 0-9 = Feb).

| Column | Meaning |
|--------|---------|
| `dataset`, `kind`, `fault`, `severity`, `rep` | as above; fault reps 0-9 |
| `gx_verdict` | Great Expectations suite verdict, 1 = flagged |
| `m1_verdict` | M1 verdict on the same batch |
| `agree` | 1 if `gx_verdict == m1_verdict` |
| `gx_failed_expectations` | `;`-joined failed GX expectations, with the column in brackets where applicable; empty if none |
| `notes` | `m1_failed=<;-joined M1 checks>;gx_rt=<seconds>s;m1_rt=<seconds>s` |

### `results/mmd_results.csv` (160 rows)

Original multivariate experiment: 2 datasets x (clean, F12 mild, F12
severe, F5 severe) x 20 reps.

| Column | Meaning |
|--------|---------|
| `dataset`, `kind`, `fault`, `severity`, `rep` | as above (`fault` is `none`, `F12`, or `F5`) |
| `mmd_full` | RBF-MMD^2 score on all standardized numerics (median-heuristic bandwidth) |
| `mmd_full_verdict` | 1 if `mmd_full` exceeds its calibrated threshold |
| `mmd_pair` | maximum RBF-MMD^2 over the reference top-3 correlated numeric pairs |
| `mmd_pair_verdict` | 1 if `mmd_pair` exceeds its calibrated threshold |
| `m2_score`, `m2_verdict` | univariate M2 score/verdict on the same batch |

Thresholds were calibrated per dataset/variant at the 95th percentile of
20 clean calibration batches (5% FAR target); the threshold values
themselves are not stored in this file.

### `results/mmd_expanded.csv` (1,120 rows)

Sensitivity follow-up on identical batches/seeds: 2 datasets x 4
conditions (clean, F12 mild, F12 severe, F5 severe) x 20 reps x 7
variants, in long format.

| Column | Meaning |
|--------|---------|
| `dataset`, `kind`, `fault`, `severity`, `rep` | as above |
| `variant` | `mmd_full_b0.5`, `mmd_full_b1`, `mmd_full_b2`, `mmd_full_bmean` (RBF-MMD bandwidth 0.5x / 1x / 2x median heuristic, or mean pairwise distance), `pca_mmd` (MMD in PCA space, 90% variance), `clf_lr` / `clf_rf` (logistic-regression / random-forest two-sample classifier, score = held-out AUC) |
| `score` | variant score (MMD^2, or AUC for the classifiers) |
| `verdict` | 1 if `score > threshold_used` |
| `threshold_used` | calibrated threshold for that dataset/variant (95th percentile of 20 clean calibration batches) |

`mmd_full_b1` rows are reused verbatim from `mmd_results.csv`
(`mmd_full`). The per-dataset calibrated thresholds are also in
`results/mmd_expanded_tau_nyc_taxi.json` and
`results/mmd_expanded_tau_citibike.json` (`taus` map plus a
`b1_verdict_match` consistency flag).

### `results/latency_results.csv` (155 rows, long format)

Streaming replay: 6 clean batches, then the fault persists for 6 more
batches. Datasets `nyc_taxi`/`citibike`; faults F1 severe, F5 severe,
F7 mild, F9 mild; 6 runs each.

| Column | Meaning |
|--------|---------|
| `dataset`, `fault`, `severity` | stream condition |
| `run` | stream repetition, 0-5 |
| `monitor` | `M1`, `M2`, or `M3` (prefix false alarms are recorded under `M3`, the OR of M1/M2) |
| `metric` | `batches_to_detection` or `prefix_false_alarm` |
| `value` | for `batches_to_detection`: batches from fault onset to first flag, 1-6, or **99 = never detected** within the 6 faulted batches (censored). For `prefix_false_alarm`: position (1-6) of a flag during the clean prefix; a row exists only when a prefix flag occurred, so absence means no prefix false alarm in that run |

### `results/cluster_bootstrap.csv` (12 rows)

Summary statistics, not per-batch: 2 datasets (taxi, Citi Bike) x 2
comparisons (`M3vM1`, `M3vM2`) x 3 methods. Online Retail is not
included in this file.

| Column | Meaning |
|--------|---------|
| `dataset`, `comparison`, `method` | `mcnemar`, `cluster_bootstrap`, or `cluster_permutation` |
| `statistic` | McNemar: discordant counts `M3 win / other win` on paired correctness over all 540 batches. Bootstrap: mean recall difference. Permutation: observed recall difference (fault batches) |
| `p_value` | McNemar chi-square (continuity-corrected); bootstrap one-sided P(diff <= 0); permutation two-sided. `0.0` means no replicate reached the observed value (p < 1/5000), or underflow for McNemar |
| `ci_lo`, `ci_hi` | bootstrap percentile 95% CI for the recall difference; empty for other methods |
| `n_cells` | number of (fault, severity) clusters, 24 |
| `note` | method parameters (B, seeds, resampling scheme) |

Recompute with `python code/cluster_stats.py` (see its header for the
one known non-bit-exact detail).

### Summary / provenance files

- `results/results_summary.md` -- overall precision/recall/F1/FAR with
  Wilson CIs, McNemar tests, per-fault recall, runtimes (auto-generated
  by `code/make_figures_rev.py`).
- `results/gx_summary.md` -- Great Expectations baseline setup, agreement
  analysis, and where GX cannot express an M1 check.
- `results/mmd_expanded_summary.md` -- multivariate sensitivity reading.
- `results/stats_methods_note.md` -- dependence structure and why
  cluster-level statistics are reported.
- `results/retail_provenance.md` -- Online Retail source, license,
  partition choice, and column mapping.
- `results/profile_check.txt` -- sampling-fidelity sanity output.

## Citation

Please cite the paper as follows:

```bibtex
@inproceedings{ali_fail_loud_fail_early,
  title     = {Fail Loud, Fail Early: A Fault-Injection Benchmark for
               Drift-Aware Data Quality Monitoring in Batch Pipelines},
  author    = {Ali, Shahzeb and Mahmood, Haroon and Rizwan, Areesha
               and Abid, Maryam},
  booktitle = {8th International Conference on Advancements in
               Computational Sciences (ICACS'27)},
  year      = {2027}
}
```

If you use the Online Retail dataset, also cite UCI dataset 352
(DOI 10.24432/C5BW33, CC BY 4.0) as described in
`results/retail_provenance.md`.

## License

The code and result files in this repository are licensed under the
Apache License, Version 2.0. See the `LICENSE` file for the full text.
Dataset licenses/terms remain with their respective sources (see
"Datasets" above); the Apache-2.0 license does not cover the datasets.
