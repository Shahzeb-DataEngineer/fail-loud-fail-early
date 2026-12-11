"""
build_retail.py — one-time data preparation for the Online Retail dataset.

Reads the raw UCI "Online Retail" workbook (../data/online_retail_raw/Online
Retail.xlsx) and writes three monthly parquet partitions used by the
fault-injection benchmark:

    ../data/retail_201105.parquet   reference (May 2011)
    ../data/retail_201106.parquet   fault substrate + clean (June 2011)
    ../data/retail_201107.parquet   clean (July 2011)

Engineered columns (documented; mirrors the citibike trip_duration_min
derivation pattern):
  * line_total          = Quantity * UnitPrice  (net line revenue, GBP)
  * line_total_inc_vat  = round(line_total * 1.2, 2)  (VAT-inclusive line
                          total at the UK 20% standard rate — a stated,
                          illustrative business-rule derivation, disclosed
                          here. It gives the F12 correlation-break fault a
                          stable, near-deterministic joint structure to
                          break, mirroring taxi's fare_amount/total_amount
                          identity; raw Pearson correlations on this data
                          are outlier-driven and seed-unstable without it.)
  * is_cancelled        = InvoiceNo startswith "C"  (cancellation flag)

Dropped column:
  * CustomerID — excluded from the stored schema entirely. Its null
    fraction (guest checkouts) swings 0.17-0.38 month-to-month across
    2010-12..2011-12, far outside the practitioner's +0.02 null-rate
    bound that M1 enforces on EVERY stored column. No 4-month window is
    both volume-stable and null-stable with it present; a practitioner
    would not put a tight null check on it either. Everything else is
    kept raw (negative quantities = returns, zero unit prices, duplicate
    rows), so the benchmark still sees realistic messiness.

Window choice (verified 2026-10-08):
  * volume: Jun -0.4%, Jul +6.7% vs May reference (M1 band is +/-15%)
  * Description nulls 0.37%/0.25%/0.39% (bound: ref + 0.02)
  * dup rates 0.0067/0.0072/0.0064 (bound: ref + 0.01)
  * new-country mass vs May: Jun 0.85%, Jul 0.73% (M1 accepted_values
    bound is 1%; Aug 2011 at 1.11% is why Aug is NOT used)
  * timeliness: batch max Jun-30 / Jul-31 > May-31 + 25d
"""
import os
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

RAW = os.path.join(DATA_DIR, "online_retail_raw", "Online Retail.xlsx")

PARTITIONS = {
    "retail_201105.parquet": "2011-05",  # reference
    "retail_201106.parquet": "2011-06",  # fault substrate (+ clean)
    "retail_201107.parquet": "2011-07",  # clean
}

COLUMNS = ["InvoiceNo", "StockCode", "Description", "Quantity", "UnitPrice",
           "line_total", "line_total_inc_vat", "InvoiceDate", "Country",
           "is_cancelled"]


def main():
    df = pd.read_excel(RAW)
    assert len(df) == 541909, f"unexpected row count {len(df)}"
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    assert df["InvoiceDate"].isna().sum() == 0

    df["line_total"] = df["Quantity"] * df["UnitPrice"]
    df["line_total_inc_vat"] = (df["line_total"] * 1.2).round(2)
    df["is_cancelled"] = df["InvoiceNo"].astype(str).str.startswith("C")
    # InvoiceNo/StockCode mix ints and 'C'-prefixed strings; store as str.
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)
    # CustomerID deliberately dropped (see module docstring).

    df["ym"] = df["InvoiceDate"].dt.to_period("M").astype(str)
    for fname, ym in PARTITIONS.items():
        part = df[df["ym"] == ym][COLUMNS].copy().reset_index(drop=True)
        out = os.path.join(DATA_DIR, fname)
        part.to_parquet(out, index=False)
        print(f"wrote {out}: {len(part)} rows, "
              f"{part['InvoiceDate'].min()} -> {part['InvoiceDate'].max()}")


if __name__ == "__main__":
    main()
