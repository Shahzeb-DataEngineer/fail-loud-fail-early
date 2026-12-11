"""
Shared utilities for the fault-injection benchmark.
"Fail Loud, Fail Early" — experiments codebase.
"""
import os
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

SAMPLE_N = 200_000        # rows per evaluated batch
KS_SUBSAMPLE = 10_000     # rows used inside two-sample tests
N_REPS = 20               # repetitions per (fault, severity)
N_CLEAN = 60              # clean control batches per dataset

TAXI = {
    "name": "nyc_taxi",
    "kind": "parquet",
    "ref": "yellow_2024-01.parquet",
    "fault_substrate": ["yellow_2024-02.parquet"],
    "clean_files": ["yellow_2024-02.parquet", "yellow_2024-03.parquet",
                    "yellow_2024-04.parquet"],
    "numeric": ["passenger_count", "trip_distance", "fare_amount", "extra",
                "mta_tax", "tip_amount", "tolls_amount", "improvement_surcharge",
                "total_amount", "congestion_surcharge", "Airport_fee"],
    "categorical": ["VendorID", "RatecodeID", "store_and_fwd_flag",
                    "PULocationID", "DOLocationID", "payment_type"],
    "timestamp": ["tpep_pickup_datetime"],
    "key_numeric": "fare_amount",
    "key_categorical": "payment_type",
    "mild_drop_col": "congestion_surcharge",
    "severe_drop_col": "fare_amount",
    "type_change_cols": ["passenger_count", "fare_amount"],
}

CITIBIKE = {
    "name": "citibike",
    "kind": "csvdir",
    "ref": "citibike_202401",
    "fault_substrate": ["citibike_202402"],
    "clean_files": ["citibike_202402"],
    "usecols": ["rideable_type", "started_at", "ended_at",
                "start_station_id", "end_station_id",
                "start_lat", "start_lng", "end_lat", "end_lng",
                "member_casual"],
    "numeric": ["start_lat", "start_lng", "end_lat", "end_lng",
                "trip_duration_min"],
    "categorical": ["rideable_type", "member_casual",
                    "start_station_id", "end_station_id"],
    "timestamp": ["started_at"],
    "key_numeric": "trip_duration_min",
    "key_categorical": "member_casual",
    "mild_drop_col": "end_lng",
    "severe_drop_col": "trip_duration_min",
    "type_change_cols": ["trip_duration_min", "start_lat"],
}

ONLINERETAIL = {
    "name": "online_retail",
    "kind": "parquet",
    "ref": "retail_201105.parquet",
    "fault_substrate": ["retail_201106.parquet"],
    "clean_files": ["retail_201106.parquet", "retail_201107.parquet"],
    # Source: UCI ML Repository "Online Retail" (dataset 352), CC BY 4.0.
    # Monthly parquet partitions built by build_retail.py from the raw
    # workbook; CustomerID dropped (guest-checkout nulls swing 0.17-0.38
    # month-to-month, outside the +0.02 null bound M1 puts on every column).
    # Batches are ~37-40k rows < SAMPLE_N, so sample_batch keeps all rows.
    # NOTE: numeric order matters for F12: _pick_corr_pair scans pairs in
    # this order, so (line_total, line_total_inc_vat) is checked first and
    # always wins the "strong" band (rho=1.0), keeping F12-severe stable.
    "numeric": ["line_total", "line_total_inc_vat", "Quantity", "UnitPrice"],
    "categorical": ["Country", "is_cancelled"],
    "timestamp": ["InvoiceDate"],
    "key_numeric": "line_total",
    "key_categorical": "Country",
    "mild_drop_col": "is_cancelled",
    "severe_drop_col": "line_total",
    "type_change_cols": ["Quantity", "line_total"],
}

DATASETS = [TAXI, CITIBIKE]


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_full(cfg, which="ref"):
    """Load the full (un-downsampled) dataframe for a dataset split."""
    if which == "ref":
        files = [cfg["ref"]]
    elif which == "fault":
        files = cfg["fault_substrate"]
    elif which == "clean":
        files = cfg["clean_files"]
    else:
        raise ValueError(which)

    if cfg["kind"] == "parquet":
        tables = [pq.read_table(os.path.join(DATA_DIR, f)) for f in files]
        df = tables[0].to_pandas()
        for t in tables[1:]:
            df = pd.concat([df, t.to_pandas()], ignore_index=True)
    else:  # csvdir
        import glob
        paths = []
        for d in files:
            paths += sorted(glob.glob(os.path.join(DATA_DIR, d, "*.csv")))
        parts = [pd.read_csv(p, usecols=cfg["usecols"],
                           dtype={"start_station_id": str,
                                  "end_station_id": str})
                 for p in paths]
        df = pd.concat(parts, ignore_index=True)
        df["started_at"] = pd.to_datetime(df["started_at"], errors="coerce")
        df["ended_at"] = pd.to_datetime(df["ended_at"], errors="coerce")
        df["trip_duration_min"] = (
            (df["ended_at"] - df["started_at"]).dt.total_seconds() / 60.0
        )
        df = df.drop(columns=["ended_at"])
    return df


def sample_batch(df, n, rng):
    """Seeded row sample of size n (or all rows if df is smaller)."""
    if len(df) <= n:
        return df.copy().reset_index(drop=True)
    idx = rng.choice(len(df), size=n, replace=False)
    return df.iloc[idx].copy().reset_index(drop=True)


# ----------------------------------------------------------------------------
# Reference profile
# ----------------------------------------------------------------------------
def column_kind(cfg, col):
    if col in cfg["numeric"]:
        return "numeric"
    if col in cfg["categorical"]:
        return "categorical"
    if col in cfg["timestamp"]:
        return "timestamp"
    return "other"


def compute_profile(df, cfg):
    """Reference profile P(R): per-column statistics used by all monitors."""
    prof = {"n_rows_full": len(df), "columns": {}}
    for col in df.columns:
        s = df[col]
        kind = column_kind(cfg, col)
        c = {"kind": kind, "null_frac": float(s.isna().mean())}
        if kind == "numeric":
            v = pd.to_numeric(s, errors="coerce").dropna()
            c.update({
                "mean": float(v.mean()), "std": float(v.std()),
                "min": float(v.min()), "max": float(v.max()),
                "q001": float(v.quantile(0.001)),
                "q999": float(v.quantile(0.999)),
                "hist": np.histogram(v, bins=20)[0].tolist(),
            })
        elif kind == "categorical":
            vc = s.astype(str).value_counts(normalize=True)
            c.update({
                "levels": vc.index.tolist()[:200],
                "dist": {k: float(x) for k, x in vc.items()},
                "n_unique": int(s.nunique()),
            })
        elif kind == "timestamp":
            v = pd.to_datetime(s, errors="coerce").dropna()
            # NOTE: raw epoch times are never compared across batches (a
            # January batch trivially "drifts" from February). Monitors use
            # the intra-period shape: hour-of-day and day-of-week profiles,
            # plus a recency (max timestamp) rule in M1.
            c.update({
                "min_ts": v.min(), "max_ts": v.max(),
                "hour_dist": {str(k): float(x) for k, x in
                              v.dt.hour.value_counts(normalize=True).items()},
                "dow_dist": {str(k): float(x) for k, x in
                             v.dt.dayofweek.value_counts(normalize=True).items()},
            })
        prof["columns"][col] = c
    # row-duplication rate on a sample (exact on full is too slow)
    sub = df.sample(min(50_000, len(df)), random_state=0)
    prof["dup_rate"] = float(sub.duplicated().mean())
    return prof


def total_variation(p, q):
    """Total variation distance between two discrete distributions (dicts)."""
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)
