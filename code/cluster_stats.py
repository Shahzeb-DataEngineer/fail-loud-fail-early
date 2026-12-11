"""
cluster_stats.py -- recompute the paired / cluster-level statistics in
results/cluster_bootstrap.csv from the per-batch verdict files
(results/results_nyc_taxi.csv, results/results_citibike.csv).

Methods (see results/stats_methods_note.md for the rationale):
  * McNemar (naive): chi-square with continuity correction on paired
    correctness (verdict == ground truth) over ALL batches, fault + clean.
  * Cluster bootstrap: resample the 24 (fault, severity) cells with
    replacement (B=5000, seed 20261008), keeping all 20 reps per cell;
    statistic is recall(M3) - recall(other) on fault batches; percentile
    95% CI and one-sided p = P(diff <= 0).
  * Cluster permutation: swap the paired M3/other verdicts within each
    fault batch with probability 0.5 (B=5000, seed 20261009);
    two-sided p = P(|d_perm| >= |d_obs|).

Usage (from the repository root):
  python code/cluster_stats.py            # print recomputed table
  python code/cluster_stats.py --write    # also write
                                          # results/cluster_bootstrap_recomputed.csv

Note on exactness: the McNemar discordant counts reproduce the released
CSV exactly (p-values agree to the precision shown in the paper; the
released CSV stored 0.0 where the p-value underflowed its computation).
The bootstrap/permutation rows reproduce the released values
to Monte-Carlo precision (same method, B, and seeds); CI endpoints and
bootstrap p-values may differ in the third decimal because the exact RNG
stream order of the original run was not preserved. Conclusions are
unchanged: every CI excludes zero.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "results")
DATASETS = ["nyc_taxi", "citibike"]
B = 5000


def load_pivot(dataset):
    df = pd.read_csv(os.path.join(RESULTS_DIR, f"results_{dataset}.csv"))
    return df.pivot_table(index=["kind", "fault", "severity", "rep"],
                          columns="monitor", values="verdict")


def main():
    rows = []
    rng_boot = np.random.default_rng(20261008)
    rng_perm = np.random.default_rng(20261009)
    for ds in DATASETS:
        piv = load_pivot(ds)
        truth = (piv.index.get_level_values("kind") == "fault").astype(int)
        fault = piv.reset_index()
        fault = fault[fault["kind"] == "fault"]
        for other in ["M1", "M2"]:
            # ---- McNemar on correctness, all batches ----
            m3_ok = piv["M3"].to_numpy() == truth
            ot_ok = piv[other].to_numpy() == truth
            win = int((~ot_ok & m3_ok).sum())   # other wrong, M3 right
            lose = int((ot_ok & ~m3_ok).sum())  # other right, M3 wrong
            stat = (abs(win - lose) - 1) ** 2 / (win + lose)
            rows.append({
                "dataset": ds, "comparison": f"M3v{other}",
                "method": "mcnemar",
                "statistic": f"{win}/{lose} (discordant, M3 win / other win)",
                "p_value": float(chi2.sf(stat, 1)),
                "ci_lo": "", "ci_hi": "", "n_cells": 24,
                "note": "McNemar chi2 with continuity correction on paired "
                        "correctness over ALL batches (fault+clean).",
            })
            # ---- cluster bootstrap over the 24 cells ----
            cell_diff = np.array([
                (g["M3"] - g[other]).mean()
                for _, g in fault.groupby(["fault", "severity"])])
            idx = rng_boot.choice(len(cell_diff), size=(B, len(cell_diff)))
            boot = cell_diff[idx].mean(axis=1)
            rows.append({
                "dataset": ds, "comparison": f"M3v{other}",
                "method": "cluster_bootstrap",
                "statistic": round(float(boot.mean()), 4),
                "p_value": float((boot <= 0).mean()),
                "ci_lo": round(float(np.quantile(boot, 0.025)), 4),
                "ci_hi": round(float(np.quantile(boot, 0.975)), 4),
                "n_cells": len(cell_diff),
                "note": "B=5000, resample 24 (fault,severity) cells w/ "
                        "replacement, 20 reps/cell kept; seed=20261008; "
                        "one-sided p = P(diff<=0)",
            })
            # ---- within-batch permutation ----
            dvec = (fault["M3"] - fault[other]).to_numpy(dtype=float)
            obs = dvec.mean()
            signs = rng_perm.choice([-1, 1], size=(B, len(dvec)))
            perm = (signs * dvec).mean(axis=1)
            rows.append({
                "dataset": ds, "comparison": f"M3v{other}",
                "method": "cluster_permutation",
                "statistic": round(float(obs), 4),
                "p_value": float((np.abs(perm) >= abs(obs)).mean()),
                "ci_lo": "", "ci_hi": "", "n_cells": len(cell_diff),
                "note": f"B=5000, swap paired M3/{other} verdicts within "
                        "each batch; seed=20261009; two-sided "
                        "p = P(|d_perm|>=|d_obs|)",
            })
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    if "--write" in sys.argv:
        path = os.path.join(RESULTS_DIR,
                            "cluster_bootstrap_recomputed.csv")
        out.to_csv(path, index=False)
        print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
