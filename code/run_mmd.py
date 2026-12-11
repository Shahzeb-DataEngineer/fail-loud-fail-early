"""
run_mmd.py — M2-mv experiment: can multivariate (joint-distribution) drift
tests catch the "silent" F12 correlation-break faults that univariate
monitors miss?

Two pre-specified variants:
  MMD-full: kernel MMD (RBF, median heuristic) on all standardized numerics.
  MMD-pair: kernel MMD per reference top-3 correlated pair; batch score =
            max over pairs. (Targets the subspace where correlation faults
            live; full-joint MMD is known to dilute under wide bandwidths.)

Compares both against univariate M2 on the same batches.
Writes: ../results/mmd_results.csv
"""
import os
import time
import gc
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from common import (DATASETS, SAMPLE_N, RESULTS_DIR, load_full, sample_batch,
                    compute_profile)
from faults import apply_fault
from monitors import mmd_rbf, evaluate_m2, attach_ref_samples

N_REPS = 20
N_CAL = 20


def seed_for(*parts):
    import hashlib
    h = hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16)


def standardize(df, cols, mean, std):
    X = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return (X.to_numpy(dtype=float) - mean) / std


def top_corr_pairs(ref_samp, num_cols, k=3):
    Xn = ref_samp[num_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    corr = Xn.corr().abs()
    pairs = []
    for i in range(len(num_cols)):
        for j in range(i + 1, len(num_cols)):
            rho = corr.iloc[i, j]
            if np.isfinite(rho):
                pairs.append((rho, num_cols[i], num_cols[j]))
    pairs.sort(reverse=True)
    return [(a, b) for rho, a, b in pairs[:k]]


def main():
    rows = []
    for cfg in DATASETS:
        name = cfg["name"]
        print(f"===== {name} =====", flush=True)
        num_cols = [c for c in cfg["numeric"]]

        ref_full = load_full(cfg, "ref")
        ref_samp = sample_batch(ref_full, 20_000,
                                np.random.default_rng(seed_for(name, "mmdref")))
        Xn = ref_samp[num_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        mean = Xn.mean().to_numpy()
        std = Xn.std().to_numpy() + 1e-9
        Xref_full = (Xn.to_numpy(dtype=float) - mean) / std
        pairs = top_corr_pairs(ref_samp, num_cols)
        print(f"  top pairs: {[(a, b) for a, b in pairs]}", flush=True)
        pair_idx = [[num_cols.index(a), num_cols.index(b)] for a, b in pairs]
        Xref_pairs = [Xref_full[:, ix] for ix in pair_idx]
        del ref_full, ref_samp, Xn
        gc.collect()

        sub_full = load_full(cfg, "fault")

        # reference profile for univariate M2 comparison
        prof_full = load_full(cfg, "ref")
        prof = compute_profile(prof_full, cfg)
        rs = sample_batch(prof_full, SAMPLE_N,
                          np.random.default_rng(seed_for(name, "mmdrs")))
        attach_ref_samples(prof, rs, cfg,
                           np.random.default_rng(seed_for(name, "mmdatt")))
        del prof_full, rs
        gc.collect()

        # ---- calibrate thresholds on clean batches ----
        cal_full, cal_pair, cal_m2 = [], [], []
        for i in range(N_CAL):
            r1 = np.random.default_rng(seed_for(name, "mmdcal", i))
            r2 = np.random.default_rng(seed_for(name, "mmdcalB", i))
            b = sample_batch(sub_full, SAMPLE_N, r1)
            Xb = standardize(b, num_cols, mean, std)
            cal_full.append(mmd_rbf(Xref_full, Xb, r2))
            cal_pair.append(max(mmd_rbf(Xr, Xb[:, ix], r2)
                                for Xr, ix in zip(Xref_pairs, pair_idx)))
            r3 = evaluate_m2(b, prof, cfg, 2.0,
                             np.random.default_rng(seed_for(name, "mmdc", i)))
            cal_m2.append(r3["score"])
            del b, Xb
        tau_full = float(np.quantile(cal_full, 0.95))
        tau_pair = float(np.quantile(cal_pair, 0.95))
        tau_m2 = float(np.quantile(cal_m2, 0.95))
        print(f"  tau_full={tau_full:.5f} tau_pair={tau_pair:.5f} "
              f"tau_m2={tau_m2:.4f}", flush=True)
        del cal_full, cal_pair, cal_m2
        gc.collect()

        # ---- evaluate ----
        for kind, fid, sev in [("clean", None, None),
                               ("fault", "F12", "mild"),
                               ("fault", "F12", "severe"),
                               ("fault", "F5", "severe")]:
            for rep in range(N_REPS):
                rb = np.random.default_rng(
                    seed_for(name, "mmd", kind, str(fid), str(sev), rep))
                b = sample_batch(sub_full, SAMPLE_N, rb)
                if fid:
                    b, _ = apply_fault(b, cfg, fid, sev, rb)
                Xb = standardize(b, num_cols, mean, std)
                s_full = mmd_rbf(Xref_full, Xb, rb)
                s_pair = max(mmd_rbf(Xr, Xb[:, ix], rb)
                             for Xr, ix in zip(Xref_pairs, pair_idx))
                r2 = evaluate_m2(b, prof, cfg, tau_m2, rb)
                rows.append({
                    "dataset": name, "kind": kind,
                    "fault": fid or "none", "severity": sev or "-",
                    "rep": rep,
                    "mmd_full": s_full, "mmd_full_verdict": int(s_full > tau_full),
                    "mmd_pair": s_pair, "mmd_pair_verdict": int(s_pair > tau_pair),
                    "m2_score": r2["score"], "m2_verdict": int(r2["verdict"]),
                })
                del b, Xb
            gc.collect()
        del sub_full
        gc.collect()
        print(f"  done {name}", flush=True)

    pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, "mmd_results.csv"),
                              index=False)
    print("saved mmd_results.csv")


if __name__ == "__main__":
    main()
