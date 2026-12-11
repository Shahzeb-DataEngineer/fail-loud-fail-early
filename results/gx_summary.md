# Supplementary real-tool baseline: Great Expectations vs M1

An honest, empirical comparison of the **real Great Expectations**
against the paper's custom rule monitor M1 ("dbt/Great-Expectations-style").
Every number below comes from an actual run; nothing is simulated or imputed.

## Setup

- **Tool**: Great Expectations **1.24.0** (real library, not a reimplementation),
  run in a dedicated venv (Python 3.12.3, **pandas 3.0.6**, numpy 2.5.3,
  scipy, pyarrow; see `code/requirements-gx.txt`).
- **Validation pattern** (GX 1.x fluent API): ephemeral `DataContext` →
  pandas datasource → dataframe asset → whole-dataframe batch definition →
  `ExpectationSuite` → `ValidationDefinition.run(batch_parameters={"dataframe": batch})`.
- **Suite construction** mirrors M1's 7 checks (`code/gx_baseline.py`);
  all parameters derived from the **January 2024 reference batch only**
  (same `compute_profile` as the main benchmark):
  1. schema (column set) → `ExpectTableColumnsToMatchSet` (+ `ExpectColumnValuesToBeInTypeList`
     with kind-derived type lists where GX can express them — see gaps);
  2. null rate → `ExpectColumnValuesToNotBeNull`, `mostly = 1 − (ref_null_frac + 0.02)`;
  3. duplicates → companion one-expectation suite: hashed full-row column +
     `ExpectColumnValuesToBeUnique`, `mostly = 1 − (ref_dup_rate + 0.01)`
     (GX has no native full-row-duplicate expectation);
  4. range → `ExpectColumnValuesToBeBetween`, `[q001, q999]`, `mostly=0.99`;
  5. accepted values → `ExpectColumnValuesToBeInSet`, low-cardinality
     categoricals only, `mostly=0.99` (native-typed reference levels, not M1's `str()` cast);
  6. volume → companion suite: `ExpectTableRowCountToBeBetween`,
     `[⌈ref·0.85⌉, ⌊ref·1.15⌋]`, evaluated on a dummy frame of length
     `n_rows_full` (GX's row-count expectation only sees the batch it is given);
  7. timeliness → **no GX equivalent**; documented manual check with exact M1
     semantics (`max_ts ≥ ref_max + 25d`), reported as `timeliness_manual`.
- Suite sizes: **52** main expectations (nyc_taxi), **24** (citibike),
  each + 1 duplicate + 1 volume companion expectation.
- **Batches**: 9 faults (F1–F8, F10) × 2 severities × 10 reps × 2 datasets =
  360 fault batches, + 10 clean controls per dataset = **380 batches**,
  200k-row seeded samples. Sampling, fault operators, seeds
  (`md5`-based `seed_for`, same scheme as `run_benchmark.py`), and
  `n_rows_full` accounting are identical to the main benchmark.
- **Paired design**: M1 (`monitors.evaluate_m1`) ran on the *identical*
  in-memory batch in the same process, so every (GX, M1) verdict pair is
  directly comparable.

## Headline result

**Verdict-level agreement: 380/380 = 100%.** On every batch, real GX and M1
reached the same fail/pass verdict.

| metric (fault batches, n=360) | GX | M1 |
|---|---|---|
| recall | 0.861 (310/360) | 0.861 (310/360) |
| clean FAR (n=20) | 0.30 (6/20) | 0.30 (6/20) |

Per-(fault, severity, dataset) agreement is 1.00 in all 36 cells. The 6 clean
"false alarms" are the *same* 6 batches for both monitors (taxi March/April
controls), both firing `{null_rate, volume}` — i.e. the real tool reproduces
the paper's "reference goes stale" finding (null-rate regime change plus
≈+20% March volume surge vs January).

## Where they agree — and the shared blind spots

Both monitors miss the same faults, for the same reason:
- **F5 mean shift (both datasets, both severities)**: the `[q001, q999]` band
  with `mostly=0.99` is too wide for 1–3σ shifts on heavy-tailed columns.
  Measured outside-band mass on F5/severe: **0.0045** (taxi `fare_amount`),
  **0.0010** (citibike `trip_duration_min`) — both below the 0.01 firing
  threshold. Identical semantics → identical miss.
- **citibike F10 mild**: 0.8 × 1.13 natural Jan→Feb uplift ≈ 0.90 of the
  January reference — inside the ±15% band. Both miss.

## Check-level attribution (where the verdicts agree but the reasons differ)

Among the 310 fault batches where both fired, **170 (55%) produced identical
check sets**. All 140 divergences are GX firing a *superset* of M1's checks:

| fault | M1 checks | GX checks | n | why |
|---|---|---|---|---|
| F1, F3 (taxi + citibike) | schema | schema, null_rate, range | 80 | A schema break **cascades** in GX: per-column expectations on the missing/renamed column also fail (one captured as an exception) instead of being skipped as in M1. Realistic GX behavior, noisier attribution. |
| F4 (taxi + citibike) | schema | schema, range | 40 | `ExpectColumnValuesToBeBetween` on a string column fails in GX; M1 skips non-numeric columns in its range check. |
| F6 (taxi only) | accepted_values | accepted_values, schema | 20 | GX's `ExpectColumnValuesToBeInTypeList` on the object-dtype column fails 100% — a **NumPy 2.x quirk** (see below). M1's kind check passes (categorical→categorical). On citibike, where the target column is pandas-3 `str` (type check skipped — see gaps), GX and M1 agree exactly on `{accepted_values}`. |

## Checks GX could not express (verified gaps — findings in themselves)

1. **Timeliness**: GX has no recency/max-timestamp expectation. Covered by a
   documented manual check with exact M1 semantics. (Never fired in this
   subset; F9 was excluded.)
2. **Dtype-kind on pandas-3 string columns**: `ExpectColumnValuesToBeInTypeList`
   cannot match a `StringDtype` column — verified that `"str"`, `"string"`,
   `"object"`, and `"StringDtype"` all fail. The check was skipped for
   `store_and_fwd_flag` (taxi) and all four citibike categoricals; M1 still
   checks them. A real GX-on-pandas-3 user silently loses dtype coverage on
   string columns.
3. **Full-row duplicates**: no native GX expectation; emulated via a hashed
   full-row column + uniqueness in a companion suite. Semantic difference:
   GX counts `duplicated(keep=False)` — *all* rows sharing a duplicated value,
   including first occurrences — while M1/pandas-default counts only subsequent
   copies (`keep='first'`). With the same `mostly` threshold GX is strictly
   more duplication-sensitive.
4. **Volume on the full row count**: GX's row-count expectation only sees the
   evaluated (sampled) batch; it was evaluated on a dummy frame of length
   `n_rows_full` to match M1's full-count semantics.

## GX quirks observed (real-tool behavior, pandas 3.0.6 / numpy 2.5.3)

- **Object-dtype columns always fail `ExpectColumnValuesToBeInTypeList` under
  NumPy 2.x**: for object dtype GX checks each *value* with
  `isinstance(x, np.object_)`, which is `False` for ordinary Python
  `int`/`str`/`float` scalars — even `type_list=["object"]` fails 100%
  (verified with a minimal probe). This is what produced GX's extra "schema"
  hit on taxi F6.
- **Missing-column expectations fail rather than skip**: `ExpectTableColumnsToMatchSet`
  fails cleanly, but column-level expectations on the missing column also
  report failure (the type-list one as a captured exception), inflating the
  failed-expectation list on F1/F3.
- `ExpectColumnValuesToBeInSet` compares natively typed values; M1
  stringifies first. No divergence observed in this subset, but int↔float
  drift on a categorical would be treated differently.

## Runtime

Per 200k-row batch on this VM (median / p90):

| dataset | GX | M1 | ratio |
|---|---|---|---|
| nyc_taxi (52+2 expectations) | 1.98s / 3.73s | 0.43s / 0.83s | **4.6×** |
| citibike (24+2 expectations) | 1.32s / 1.80s | 0.11s / 0.15s | **12.0×** |

GX is several times slower per batch than the hand-rolled monitor — expected
for a general validation framework (metric graph resolution per batch), and
relevant if GX were run at the paper's full 12-fault × 20-rep scale.

## Limitations of this supplementary comparison

- **Fault subset**: 9 of 12 faults. F9 (late data) would exercise only the
  manual timeliness check; F11 (variance inflation) and F12 (correlation
  break) are drift-detector territory by design and outside any rule monitor's
  scope.
- **10 reps** per cell vs 20 in the main benchmark (same seeds, reps 0–9).
- **Harness fidelity verified**: all 360 M1 verdicts in this sweep are
  **bit-identical** to the main benchmark's M1 verdicts for the same
  (dataset, fault, severity, rep) — the paired comparison rests on identical
  batches.
- **Single stack**: GX 1.24.0 / pandas 3.0.6 / NumPy 2.5.3. The pandas-3
  string-dtype and NumPy-2 `isinstance` findings are version-dependent; GX on
  pandas 2.x would behave differently.
- **Suite built by the experimenters**: `mostly` values and the
  hash-for-duplicates emulation are our honest best mapping, not necessarily
  what a given practitioner would write.
- **Verdict agreement ≠ check-level identity**: agreement is 100% at verdict
  level but only 55% at check-set level among fired fault batches — the
  attribution table above is the more careful claim.

## Files

- `results/gx_results.csv` — 380 rows:
  `dataset, kind, fault, severity, rep, gx_verdict, m1_verdict, agree,
  gx_failed_expectations, notes`
  (`notes` carries `m1_failed=<checks>;gx_rt=<s>;m1_rt=<s>`).
- `code/gx_baseline.py` — suite builder + `evaluate_gx`.
- `code/run_gx_shard.py`, `code/build_gx_profiles.py` —
  sharded runner and profile builder .
- `results/gx_profile_{nyc_taxi,citibike}.pkl` — January profiles +
  suite metadata, regenerated by `code/build_gx_profiles.py`
  (not shipped; binary pickle).
