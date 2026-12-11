# Online Retail dataset — provenance & benchmark notes

Third benchmark dataset for the fault-injection study ("Fail Loud, Fail Early").
Unlike NYC Taxi and Citi Bike (both NYC urban mobility), this is **e-commerce /
online retail** — a genuinely different domain, as requested in review.

## Source & license

- **Dataset:** "Online Retail", UCI Machine Learning Repository, dataset **352**
- **Dataset page:** https://archive.ics.uci.edu/dataset/352/online+retail
- **Direct download used:** https://archive.ics.uci.edu/static/public/352/online+retail.zip
- **DOI:** 10.24432/C5BW33 — **License:** Creative Commons Attribution 4.0 (CC BY 4.0)
- **Donor / citation:** Dr Daqing Chen (London South Bank University);
  Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository.
- **Accessed / downloaded:** 2026-10-08 (no login required; direct public download)
- **Archive received:** `online_retail.zip`, 23,715,478 bytes
  (sha256 `f5385cbb54bbebf7196389109c6b0621…`), containing `Online Retail.xlsx`
  (23,715,344 bytes, archived 2023-05-22)
- **Raw content:** 541,909 rows × 8 columns — one row per invoice line for a
  UK-based non-store online retailer (gift-ware / home accents), `InvoiceDate`
  from 2010-12-01 08:26 to 2011-12-09 12:50. Invoices starting with `C` are
  cancellations; negative `Quantity` rows are returns; some `UnitPrice` are 0.
  All of this messiness is kept raw — nothing is cleaned.

## Monthly row counts (raw workbook)

| Month   | Rows  | Month   | Rows  | Month   | Rows  |
|---------|-------|---------|-------|---------|-------|
| 2010-12 | 42,481| 2011-04 | 29,916| 2011-08 | 35,284|
| 2011-01 | 35,147| 2011-05 | 37,030| 2011-09 | 50,226|
| 2011-02 | 27,707| 2011-06 | 36,874| 2011-10 | 60,742|
| 2011-03 | 36,748| 2011-07 | 39,518| 2011-11 | 84,711|
|         |       |         |       | 2011-12 | 25,525 (partial — data ends Dec 9)|

## Partitions used in the benchmark

Built by `code/build_retail.py` → `data/`:

| Role            | File                   | Month   | Rows   |
|-----------------|------------------------|---------|--------|
| reference       | `retail_201105.parquet`| 2011-05 | 37,030 |
| fault substrate | `retail_201106.parquet`| 2011-06 | 36,874 |
| clean controls  | `retail_201106.parquet`, `retail_201107.parquet` | 2011-06, 2011-07 | 36,874 / 39,518 |

**Window justification (verified 2026-10-08).** May→Jul 2011 is the only
stretch that is simultaneously stable on every M1 gate: volume −0.4% / +6.7%
vs May (M1 band ±15%); duplicate rates 0.67% / 0.72% / 0.64% (bound ref+0.01);
new-country mass vs May 0.85% / 0.73% (M1 accepted_values bound 1% — Aug 2011
is 1.11%, which is why August is *not* used); Description nulls
0.37% / 0.25% / 0.39% (bound ref+0.02); batch max timestamps pass the
timeliness gate (ref max + 25d). No 4-consecutive-month window is usable.

## Column mapping (stored schema → role)

| Stored column        | Source / derivation                                   | Role in cfg         |
|----------------------|-------------------------------------------------------|---------------------|
| `InvoiceNo`          | raw, cast to str (mixes ints and `C…` cancellations)   | other (schema-checked) |
| `StockCode`          | raw, cast to str                                      | other (schema-checked) |
| `Description`        | raw                                                   | other (schema-checked) |
| `Quantity`           | raw (int; negatives = returns)                        | numeric             |
| `UnitPrice`          | raw (float, GBP; zeros occur)                         | numeric             |
| `line_total`         | `Quantity × UnitPrice` (net line revenue, GBP)        | numeric, **key_numeric** |
| `line_total_inc_vat` | `round(line_total × 1.2, 2)` — VAT-inclusive total at the UK 20% standard rate; a stated, illustrative business-rule derivation (same pattern as Citi Bike's derived `trip_duration_min`) | numeric |
| `InvoiceDate`        | raw datetime                                          | **timestamp**       |
| `Country`            | raw (38 levels, ~90% United Kingdom)                   | categorical, **key_categorical** |
| `is_cancelled`       | `InvoiceNo` startswith `C`                            | categorical         |

`key_numeric = line_total`, `key_categorical = Country`,
`mild_drop_col = is_cancelled`, `severe_drop_col = line_total`,
`type_change_cols = [Quantity, line_total]`.

**Dropped:** `CustomerID` is excluded from the stored schema entirely. Its
null fraction (guest checkouts) swings 0.17–0.38 month-to-month, far outside
the practitioner `+0.02` null-rate bound M1 enforces on *every* stored column —
no 4-month window is both volume-stable and null-stable with it present.
A practitioner would not put a tight null check on it either.

**Batch-size note:** monthly frames (~37–40k rows) are smaller than the
harness's `SAMPLE_N = 200_000`, so `sample_batch` keeps all rows. Consequences:
the 30 M2-calibration batches are 30 identical copies of June (tau = 0.1389);
clean controls are 30× June + 30× July identical batches; fault batches still
differ across reps via the per-rep fault rng. This is by design (task spec).

## Per-fault affected columns (from `results_online_retail.csv`)

| Fault | Mild affects | Severe affects |
|-------|--------------|----------------|
| F1 column dropped | `is_cancelled` | `line_total` |
| F2 column added | `ingest_batch_tag` (constant `"2024-02"`) | `sensor_noise` (N(0,1)) |
| F3 column renamed | `line_total_inc_vat` → `…_v2` | `Quantity`, `UnitPrice` → `…_new` |
| F4 type changed | `Quantity` → str | `Quantity`, `line_total` → str |
| F5 mean shift | `line_total` (+1σ) | `line_total` (+3σ) |
| F6 new category | `Country` (+2% `__NEW_LEVEL__`) | `Country` (+10% `__NEW_LEVEL__`) |
| F7 null burst | `line_total` (5% NaN) | `line_total` (20% NaN) |
| F8 duplicate burst | `<rows>` (+5%) | `<rows>` (+15%) |
| F9 late data | `InvoiceDate` (−7d) | `InvoiceDate` (−30d) |
| F10 volume drop | `<rows>` (−20%) | `<rows>` (−50%) |
| F11 variance inflation | `line_total` (×1.5) | `line_total` (×2.5) |
| F12 correlation break | see below | `line_total` + `line_total_inc_vat` (20/20 batches, ρ = 1.000) |

**F12 detail.** Raw Pearson correlations on this data are
outlier-driven (a handful of ±£8,143 single-unit accounting adjustments) and
seed-unstable across the 20k-row subsamples `_pick_corr_pair` uses — without a
stable pair the "strong" fallback sometimes picked pairs as weak as ρ = 0.17,
which would make F12 a near-no-op. The derived `line_total_inc_vat` column
gives F12 a stable, near-deterministic joint structure (the VAT accounting
identity, ρ = 1.0), mirroring taxi's `fare_amount`/`total_amount` identity;
`cfg["numeric"]` is ordered so this pair is scanned first and always wins the
"strong" band. Empirical mild picks (20 benchmark reps): 15/20 reps the
fallback `(line_total, line_total_inc_vat)` at ρ = 1.0, 1/20
`(line_total, Quantity)`, 1/20 `(line_total, UnitPrice)`, 3/20
`(line_total_inc_vat, UnitPrice)` — all valid joint-structure breaks with
preserved marginals; per-rep truth is in the CSV's `affected` column.

## Benchmark results (headline)

Run: `code/run_benchmark_retail.py` (reuses `run_benchmark.main()`
unchanged, `DATASETS` overridden with `[ONLINERETAIL]`; deterministic
`seed_for("online_retail", …)` seeds). Output
`results/results_online_retail.csv` — 1,620 rows
(480 fault batches + 60 clean × 3 monitors), columns identical to
`results_nyc_taxi.csv`. Runtime 2.5 min.

| Monitor | Overall recall (480 fault batches) | FAR (60 clean) |
|---------|-------------------------------------|----------------|
| M1 rule-based | 0.792 | 0.000 |
| M2 statistical | 0.385 | 0.000 |
| M3 hybrid | **0.917** | **0.000** |

Notable per-fault behaviour: F12 recall is 0.0 on all monitors — the expected
blind spot (joint structure broken, marginals preserved; univariate monitors
cannot see it — this is what the separate MMD/M2-mv experiment addresses).
F9-severe is caught by M2 (1.0) because a 30-day shift moves the day-of-week
profile, while the 7-day mild shift leaves it intact (M2 0.0, M1 timeliness
catches both). F5-mild/F11 are M2-only catches; F1/F2/F3/F4/F6/F7 are
M1-only — the two monitors are complementary, and M3 gets 1.0 on every
fault except F12.

## Files

- `code/build_retail.py` — raw workbook → monthly parquet partitions
- `code/run_benchmark_retail.py` — benchmark runner (retail only)
- `code/common.py` — `ONLINERETAIL` config (TAXI/CITIBIKE untouched)
- `data/online_retail.zip`, `online_retail_raw/Online Retail.xlsx` — raw source
- `data/retail_20110{5,6,7}.parquet` — benchmark partitions
- `results/results_online_retail.csv` — benchmark output
- `data/README.md` — download/build instructions
