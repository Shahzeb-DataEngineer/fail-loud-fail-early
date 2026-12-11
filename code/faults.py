"""
Fault-injection library: 12 fault operators (F1..F12) x 2 severities.
Each operator: apply_fault(df, cfg, fault_id, severity, rng)
  -> (faulty_df, affected_columns, n_rows_full_before_sampling)
Faults are applied to the FULL batch; the caller records the full row count
(volume signal) and then downsamples for profile-based checks.
"""
import numpy as np
import pandas as pd

from common import column_kind

SEVERITIES = ["mild", "severe"]

FAULT_INFO = {
    "F1":  "column dropped",
    "F2":  "column added",
    "F3":  "column renamed",
    "F4":  "column type changed",
    "F5":  "mean shift (numeric)",
    "F6":  "new category level",
    "F7":  "null burst",
    "F8":  "duplicate burst",
    "F9":  "late-arriving data (timestamp shift)",
    "F10": "volume drop",
    "F11": "variance inflation",
    "F12": "correlation break (joint structure, marginals preserved)",
}


def _pick_corr_pair(df, cfg, rng, strength):
    """Pick a numeric column pair with |rho| in a target band."""
    num = [c for c in cfg["numeric"] if c in df.columns]
    sub = df[num].select_dtypes(include=[np.number]).dropna()
    if len(sub) < 1000:
        sub = df[num].select_dtypes(include=[np.number])
    sub = sub.sample(min(20_000, len(sub)), random_state=int(rng.integers(1e9)))
    corr = sub.corr().abs()
    best, best_rho = None, None
    for i in range(len(num)):
        for j in range(i + 1, len(num)):
            a, b = num[i], num[j]
            if a not in corr.columns or b not in corr.columns:
                continue
            rho = corr.loc[a, b]
            if not np.isfinite(rho):
                continue
            if strength == "strong" and rho > 0.8:
                return a, b, float(rho)
            if strength == "mild" and 0.25 < rho < 0.65:
                if best is None or abs(rho - 0.45) < abs(best_rho - 0.45):
                    best, best_rho = (a, b), rho
    if best is not None:
        return best[0], best[1], float(best_rho)
    # fallback: strongest available pair
    iu = np.triu_indices(len(num), 1)
    vals = corr.to_numpy()[iu]
    k = int(np.nanargmax(vals))
    return num[iu[0][k]], num[iu[1][k]], float(vals[k])


def apply_fault(df, cfg, fault_id, severity, rng):
    df = df.copy()
    affected = []

    if fault_id == "F1":  # column dropped
        col = cfg["mild_drop_col"] if severity == "mild" else cfg["severe_drop_col"]
        df = df.drop(columns=[col])
        affected = [col]

    elif fault_id == "F2":  # column added
        if severity == "mild":
            df["ingest_batch_tag"] = "2024-02"
            affected = ["ingest_batch_tag"]
        else:
            df["sensor_noise"] = rng.normal(0, 1, size=len(df))
            affected = ["sensor_noise"]

    elif fault_id == "F3":  # column renamed
        if severity == "mild":
            src = [c for c in df.columns if column_kind(cfg, c) == "numeric"][3]
            df = df.rename(columns={src: src + "_v2"})
            affected = [src]
        else:
            num = [c for c in df.columns if column_kind(cfg, c) == "numeric"]
            df = df.rename(columns={num[0]: num[0] + "_new", num[1]: num[1] + "_new"})
            affected = num[:2]

    elif fault_id == "F4":  # type change
        cols = cfg["type_change_cols"]
        cols = [cols[0]] if severity == "mild" else cols
        cols = [c for c in cols if c in df.columns]
        for c in cols:
            df[c] = df[c].astype(str)
        affected = cols

    elif fault_id == "F5":  # mean shift
        col = cfg["key_numeric"]
        k = 1.0 if severity == "mild" else 3.0
        sigma = df[col].std()
        df[col] = df[col] + k * sigma
        affected = [col]

    elif fault_id == "F6":  # new category
        col = cfg["key_categorical"]
        frac = 0.02 if severity == "mild" else 0.10
        # astype(object): pandas>=3 refuses str into int columns in place
        df[col] = df[col].astype(object)
        idx = rng.choice(len(df), size=int(frac * len(df)), replace=False)
        df.loc[df.index[idx], col] = "__NEW_LEVEL__"
        affected = [col]

    elif fault_id == "F7":  # null burst
        col = cfg["key_numeric"]
        frac = 0.05 if severity == "mild" else 0.20
        idx = rng.choice(len(df), size=int(frac * len(df)), replace=False)
        df.loc[df.index[idx], col] = np.nan
        affected = [col]

    elif fault_id == "F8":  # duplicate burst
        frac = 0.05 if severity == "mild" else 0.15
        idx = rng.choice(len(df), size=int(frac * len(df)), replace=False)
        df = pd.concat([df, df.iloc[idx]], ignore_index=True)
        affected = ["<rows>"]

    elif fault_id == "F9":  # late data: event timestamps shifted back
        col = cfg["timestamp"][0]
        days = 7 if severity == "mild" else 30
        df[col] = pd.to_datetime(df[col], errors="coerce") - pd.Timedelta(days=days)
        affected = [col]

    elif fault_id == "F10":  # volume drop
        frac = 0.20 if severity == "mild" else 0.50
        keep = rng.choice(len(df), size=int((1 - frac) * len(df)), replace=False)
        df = df.iloc[np.sort(keep)].reset_index(drop=True)
        affected = ["<rows>"]

    elif fault_id == "F11":  # variance inflation
        col = cfg["key_numeric"]
        k = 1.5 if severity == "mild" else 2.5
        mu = df[col].mean()
        df[col] = mu + k * (df[col] - mu)
        affected = [col]

    elif fault_id == "F12":  # correlation break: permute one col of a pair
        strength = "mild" if severity == "mild" else "strong"
        a, b, rho = _pick_corr_pair(df, cfg, rng, strength)
        perm = rng.permutation(len(df))
        df[b] = df[b].to_numpy()[perm]
        affected = [a, b]

    else:
        raise ValueError(fault_id)

    return df, affected
