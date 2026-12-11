"""Build + pickle the January reference profile and GX suite metadata.

Usage: python build_gx_profiles.py <nyc_taxi|citibike>
One foreground run per dataset. Mirrors run_benchmark.py step 1 exactly
(full January batch -> compute_profile), then extracts the picklable
reference metadata the GX suite builder needs.
"""
import os
import sys
import time
import pickle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from common import DATASETS, RESULTS_DIR, load_full, compute_profile
from gx_baseline import extract_ref_meta

name = sys.argv[1]
cfg = next(c for c in DATASETS if c["name"] == name)

t0 = time.time()
print(f"[{name}] loading January reference...", flush=True)
ref_full = load_full(cfg, "ref")
print(f"[{name}] ref rows={len(ref_full)} cols={len(ref_full.columns)} "
      f"({time.time()-t0:.1f}s)", flush=True)

t1 = time.time()
profile = compute_profile(ref_full, cfg)
ref_meta = extract_ref_meta(ref_full, profile, cfg)
print(f"[{name}] profile+meta done ({time.time()-t1:.1f}s); "
      f"dup_rate={profile['dup_rate']:.4f}", flush=True)
del ref_full

out = os.path.join(RESULTS_DIR, f"gx_profile_{name}.pkl")
with open(out, "wb") as f:
    pickle.dump({"profile": profile, "ref_meta": ref_meta,
                 "cfg_name": name}, f)
print(f"[{name}] saved {out} in {time.time()-t0:.1f}s total", flush=True)
