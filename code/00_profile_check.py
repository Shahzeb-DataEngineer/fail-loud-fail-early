"""
00_profile_check.py — verify that 200k seeded samples faithfully represent the
full batches, and inspect numeric correlation structure (for F12 fault design).
Writes: ../results/profile_check.txt
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from common import (DATASETS, SAMPLE_N, load_full, sample_batch,
                    compute_profile, total_variation)

rng = np.random.default_rng(7)
lines = []

for cfg in DATASETS:
    lines.append(f"=== {cfg['name']} ===")
    full = load_full(cfg, "ref")
    lines.append(f"full ref rows: {len(full)}, cols: {len(full.columns)}")
    samp = sample_batch(full, SAMPLE_N, rng)
    lines.append(f"sample rows: {len(samp)}")

    max_ks, max_tv = 0.0, 0.0
    for c in full.columns:
        s = full[c]
        if pd.api.types.is_numeric_dtype(s.dtype):
            a = s.dropna().to_numpy()
            b = samp[c].dropna().to_numpy()
            n = min(20_000, len(a), len(b))
            ks = ks_2samp(a[rng.choice(len(a), n, replace=False)],
                          b[rng.choice(len(b), n, replace=False)]).statistic
            max_ks = max(max_ks, ks)
        elif not pd.api.types.is_datetime64_any_dtype(s.dtype):
            pa = s.astype(str).value_counts(normalize=True)
            pb = samp[c].astype(str).value_counts(normalize=True)
            tv = total_variation(dict(pa), dict(pb))
            max_tv = max(max_tv, tv)
    lines.append(f"max KS(numeric sample vs full): {max_ks:.4f}")
    lines.append(f"max TV(categorical sample vs full): {max_tv:.4f}")

    # correlation structure among numerics
    num = [c for c in cfg["numeric"] if c in full.columns]
    sub = full[num].select_dtypes(include=[np.number]).sample(
        20_000, random_state=1).dropna()
    corr = sub.corr().abs()
    pairs = []
    for i in range(len(num)):
        for j in range(i + 1, len(num)):
            a, b = num[i], num[j]
            if a in corr.columns and b in corr.columns:
                pairs.append((corr.loc[a, b], a, b))
    pairs.sort(reverse=True)
    lines.append("top correlated pairs:")
    for rho, a, b in pairs[:5]:
        lines.append(f"  {a} x {b}: rho={rho:.3f}")
    mild = [p for p in pairs if 0.25 < p[0] < 0.65]
    lines.append(f"mild-band candidates: {[(a, b, round(r, 3)) for r, a, b in mild[:5]]}")
    lines.append("")

    # profile timing sanity
    import time
    t0 = time.time()
    compute_profile(samp, cfg)
    lines.append(f"compute_profile on sample: {time.time()-t0:.1f}s")
    lines.append("")
    del full, samp

with open("../results/profile_check.txt", "w") as f:
    f.write("\n".join(lines))
print("\n".join(lines))
