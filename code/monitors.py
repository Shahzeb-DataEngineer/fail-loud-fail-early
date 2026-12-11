"""
Monitors under test:
  M1 rule-based  (dbt / Great-Expectations-style expectations from reference)
  M2 statistical (per-column two-sample tests -> max drift score vs threshold)
  M3 hybrid      (M1 hard gates OR M2 soft signal)
  + mmd_rbf helper for the M2-mv multivariate variant (separate experiment).

evaluate_*() -> dict(verdict=bool, score=float in [0,1], detail=str,
                     top_columns=list)
"""
import time
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from common import column_kind, total_variation, KS_SUBSAMPLE


def actual_kind(s):
    if pd.api.types.is_numeric_dtype(s.dtype):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(s.dtype):
        return "timestamp"
    return "categorical"


def kind_compatible(declared, actual):
    """Whether an observed dtype-kind is acceptable for a declared column.

    Integer-coded categoricals (e.g. VendorID as int32) and int<->float
    drift from null injection are normal; a numeric column arriving as
    strings is not.
    """
    if declared == "numeric":
        return actual == "numeric"
    if declared == "categorical":
        return actual in ("numeric", "categorical")
    if declared == "timestamp":
        return actual == "timestamp"
    return True  # "other" columns: anything goes


# ---------------------------------------------------------------- M1: rules
def evaluate_m1(batch, profile, cfg, n_rows_full):
    t0 = time.time()
    failed, notes = [], []
    prof_cols = profile["columns"]

    # 1. schema conformance: column set + dtype-kind compatibility
    if set(batch.columns) != set(prof_cols):
        missing = set(prof_cols) - set(batch.columns)
        extra = set(batch.columns) - set(prof_cols)
        failed.append("schema")
        notes.append(f"schema: missing={sorted(missing)} extra={sorted(extra)}")
    else:
        kind_bad = [c for c in batch.columns
                    if not kind_compatible(prof_cols[c]["kind"],
                                           actual_kind(batch[c]))]
        if kind_bad:
            failed.append("schema")
            notes.append(f"schema: dtype-kind changed: {kind_bad}")

    # 2. null-rate bound
    for c in batch.columns:
        if c not in prof_cols:
            continue
        nf = float(batch[c].isna().mean())
        if nf > prof_cols[c]["null_frac"] + 0.02:
            failed.append("null_rate")
            notes.append(f"null_rate: {c} {nf:.3f} > ref "
                         f"{prof_cols[c]['null_frac']:.3f}+0.02")
            break

    # 3. duplication bound
    dup = float(batch.duplicated().mean())
    if dup > profile["dup_rate"] + 0.01:
        failed.append("duplicates")
        notes.append(f"duplicates: {dup:.3f} > ref {profile['dup_rate']:.3f}+0.01")

    # 4. range bound (numeric): mass outside [q001, q999] <= 1%
    for c in cfg["numeric"]:
        if c not in batch.columns or c not in prof_cols:
            continue
        if actual_kind(batch[c]) != "numeric":
            continue
        v = pd.to_numeric(batch[c], errors="coerce").dropna()
        if len(v) == 0:
            continue
        lo, hi = prof_cols[c]["q001"], prof_cols[c]["q999"]
        outside = float(((v < lo) | (v > hi)).mean())
        if outside > 0.01:
            failed.append("range")
            notes.append(f"range: {c} outside-mass {outside:.3f} > 0.01")
            break

    # 5. accepted values: for LOW-cardinality categoricals only
    # (high-cardinality IDs churn naturally; practitioners do not put
    # accepted_values on them). Nulls excluded — covered by check 2.
    for c in cfg["categorical"]:
        if c not in batch.columns or c not in prof_cols:
            continue
        if prof_cols[c]["n_unique"] > 50:
            continue
        if not kind_compatible("categorical", actual_kind(batch[c])):
            continue
        levels = set(prof_cols[c]["levels"])
        s = batch[c].dropna()
        if len(s) == 0:
            continue
        unseen_mass = float((~s.astype(str).isin(levels)).mean())
        if unseen_mass > 0.01:
            failed.append("accepted_values")
            notes.append(f"accepted_values: {c} unseen-mass {unseen_mass:.3f}")
            break

    # 6. volume bound: full row count within +-15% of reference.
    # (15% covers natural month-to-month variation: taxi -6%/+8%,
    #  citibike +13% Jan->Feb 2024; the mild volume fault at -20% sits
    #  just outside the band, i.e. a genuinely hard case.)
    vol = abs(n_rows_full - profile["n_rows_full"]) / profile["n_rows_full"]
    if vol > 0.15:
        failed.append("volume")
        notes.append(f"volume: {n_rows_full} vs ref {profile['n_rows_full']}")

    # 7. timeliness: a monthly batch's max event time should be at least
    # ~25 days after the reference batch's max (one month cadence).
    for c in cfg["timestamp"]:
        if c not in batch.columns:
            continue
        v = pd.to_datetime(batch[c], errors="coerce").dropna()
        if len(v) == 0:
            continue
        ref_max = prof_cols[c]["max_ts"]
        if v.max() < ref_max + pd.Timedelta(days=25):
            failed.append("timeliness")
            notes.append(f"timeliness: {c} max {v.max()} < ref+25d")
            break

    score = min(1.0, len(set(failed)) / 7.0)
    return {"verdict": bool(failed), "score": score,
            "detail": "; ".join(notes) if notes else "all checks passed",
            "failed_checks": sorted(set(failed)),
            "runtime_s": time.time() - t0}


# ------------------------------------------------------- M2: statistical
def _subsample(a, n, rng):
    a = np.asarray(a)
    if len(a) > n:
        a = a[rng.choice(len(a), size=n, replace=False)]
    return a


def column_drift(batch_col, prof_col, rng):
    """Drift magnitude in [0,1] for one column vs its reference profile."""
    kind = prof_col["kind"]
    if kind == "numeric":
        v = pd.to_numeric(batch_col, errors="coerce").dropna().to_numpy()
        if len(v) < 10:
            return 0.0
        # reference empirical sample: reconstruct from stored histogram is
        # lossy; instead compare against a fresh reference sample passed via
        # prof_col['ref_sample'] (attached at calibration time).
        ref = prof_col.get("ref_sample")
        if ref is None:
            return 0.0
        return float(ks_2samp(_subsample(v, KS_SUBSAMPLE, rng),
                              _subsample(ref, KS_SUBSAMPLE, rng)).statistic)
    if kind == "categorical":
        vc = batch_col.astype(str).value_counts(normalize=True)
        return total_variation(dict(vc), prof_col["dist"])
    if kind == "timestamp":
        # intra-period shape only (see compute_profile note): hour-of-day
        # and day-of-week distributions; raw epochs always "drift".
        v = pd.to_datetime(batch_col, errors="coerce").dropna()
        if len(v) < 10:
            return 0.0
        hb = {str(k): float(x) for k, x in
              v.dt.hour.value_counts(normalize=True).items()}
        db = {str(k): float(x) for k, x in
              v.dt.dayofweek.value_counts(normalize=True).items()}
        return max(total_variation(hb, prof_col["hour_dist"]),
                   total_variation(db, prof_col["dow_dist"]))
    return 0.0


def evaluate_m2(batch, profile, cfg, tau, rng):
    t0 = time.time()
    prof_cols = profile["columns"]
    scores = {}
    for c in prof_cols:
        if c not in batch.columns:
            continue
        declared = prof_cols[c]["kind"]
        if not kind_compatible(declared, actual_kind(batch[c])):
            scores[c] = 1.0  # e.g. numeric column arriving as strings
            continue
        scores[c] = column_drift(batch[c], prof_cols[c], rng)
    s = max(scores.values()) if scores else 0.0
    top = sorted(scores, key=scores.get, reverse=True)[:3]
    return {"verdict": bool(s > tau), "score": float(s),
            "detail": f"max drift {s:.3f} vs tau {tau:.3f}",
            "top_columns": top, "col_scores": scores,
            "runtime_s": time.time() - t0}


def attach_ref_samples(profile, ref_df, cfg, rng, n=KS_SUBSAMPLE):
    """Attach empirical reference samples (for two-sample tests) to profile."""
    for c, pc in profile["columns"].items():
        if c not in ref_df.columns:
            continue
        if pc["kind"] == "numeric":
            v = pd.to_numeric(ref_df[c], errors="coerce").dropna().to_numpy()
            pc["ref_sample"] = _subsample(v, n, rng)


# ------------------------------------------------------- M3: hybrid
def evaluate_m3(batch, profile, cfg, n_rows_full, tau, rng):
    t0 = time.time()
    r1 = evaluate_m1(batch, profile, cfg, n_rows_full)
    r2 = evaluate_m2(batch, profile, cfg, tau, rng)
    verdict = r1["verdict"] or r2["verdict"]
    score = max(r1["score"], r2["score"])
    detail = f"gates: {r1['failed_checks'] or 'none'} | drift: {r2['detail']}"
    return {"verdict": verdict, "score": score, "detail": detail,
            "m1": r1, "m2": r2, "runtime_s": time.time() - t0}


# ------------------------------------------------------- MMD (M2-mv)
def mmd_rbf(X, Y, rng, n_max=1500):
    """Biased MMD^2 with RBF kernel, median-heuristic bandwidth."""
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if len(X) > n_max:
        X = X[rng.choice(len(X), n_max, replace=False)]
    if len(Y) > n_max:
        Y = Y[rng.choice(len(Y), n_max, replace=False)]
    Z = np.vstack([X, Y])
    d2 = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    triu = d2[np.triu_indices(len(Z), 1)]
    gamma = float(np.median(triu)) if np.median(triu) > 0 else 1.0

    def K(A, B):
        d = ((A[:, None, :] - A[None, :, :]) ** 2).sum(-1) if B is A else \
            ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
        return np.exp(-d / (2 * gamma))

    return float(K(X, X).mean() + K(Y, Y).mean() - 2 * K(X, Y).mean())
