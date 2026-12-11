"""One foreground shard of the real-GX baseline sweep.

Usage:
  python run_gx_shard.py <dataset> fault <FID> [mild|severe]
  python run_gx_shard.py <dataset> clean

Appends rows to ../results/gx_results.csv with columns:
  dataset, kind, fault, severity, rep, gx_verdict, m1_verdict, agree,
  gx_failed_expectations, notes

Sampling/fault/seeding mirrors run_benchmark.py exactly (10 reps here):
  seed_for(name, fid, sev, rep) for faults,
  seed_for(name, "clean", ci, i) for clean controls.
n_rows_full follows run_benchmark.py (F10 shrinks the full count; the GX
volume expectation is evaluated on a dummy frame of that length).
"""
import os
import sys
import time
import gc
import csv
import hashlib
import pickle
import warnings

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from common import (DATASETS, SAMPLE_N, RESULTS_DIR, load_full, sample_batch)
from faults import SEVERITIES, apply_fault
from monitors import evaluate_m1
from gx_baseline import build_gx_bundle, evaluate_gx

OUT = os.path.join(RESULTS_DIR, "gx_results.csv")
HEADER = ["dataset", "kind", "fault", "severity", "rep",
          "gx_verdict", "m1_verdict", "agree",
          "gx_failed_expectations", "notes"]


def seed_for(*parts):
    h = hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16)


def write_rows(rows):
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        if new:
            w.writeheader()
        w.writerows(rows)


def main():
    t0 = time.time()
    name, mode = sys.argv[1], sys.argv[2]
    cfg = next(c for c in DATASETS if c["name"] == name)

    with open(os.path.join(RESULTS_DIR, f"gx_profile_{name}.pkl"),
              "rb") as f:
        saved = pickle.load(f)
    profile, ref_meta = saved["profile"], saved["ref_meta"]
    print(f"[{name}/{mode}] building GX bundle...", flush=True)
    bundle = build_gx_bundle(profile, cfg, ref_meta)
    print(f"[{name}/{mode}] bundle ready "
          f"({bundle['n_expectations_main']} main expectations)", flush=True)

    rows = []
    if mode == "fault":
        fid = sys.argv[3]
        sevs = [sys.argv[4]] if len(sys.argv) > 4 else SEVERITIES
        sub_full = load_full(cfg, "fault")
        n_sub_full = len(sub_full)
        print(f"[{name}] substrate rows={n_sub_full}", flush=True)
        for sev in sevs:
            for rep in range(10):
                rng = np.random.default_rng(seed_for(name, fid, sev, rep))
                b = sample_batch(sub_full, SAMPLE_N, rng)
                b_fault, _ = apply_fault(b, cfg, fid, sev, rng)
                n_full = (int(n_sub_full * (0.8 if sev == "mild" else 0.5))
                          if fid == "F10" else n_sub_full)
                r1 = evaluate_m1(b_fault, profile, cfg, n_full)
                rg = evaluate_gx(b_fault, bundle, n_full)
                rows.append({
                    "dataset": name, "kind": "fault", "fault": fid,
                    "severity": sev, "rep": rep,
                    "gx_verdict": int(rg["verdict"]),
                    "m1_verdict": int(r1["verdict"]),
                    "agree": int(rg["verdict"] == r1["verdict"]),
                    "gx_failed_expectations":
                        ";".join(rg["failed_expectations"]),
                    "notes": ("m1_failed=" + ";".join(r1["failed_checks"]) +
                              f";gx_rt={rg['runtime_s']:.2f}s"
                              f";m1_rt={r1['runtime_s']:.2f}s"),
                })
                del b, b_fault
            gc.collect()
            print(f"[{name}/{fid}/{sev}] done "
                  f"({time.time()-t0:.0f}s elapsed)", flush=True)
        del sub_full
    elif mode == "clean":
        # 10 controls/dataset, same per-file seeds as run_benchmark.py:
        # taxi: Feb x4, Mar x3, Apr x3 ; citibike: Feb x10
        plan = []
        if name == "nyc_taxi":
            counts = [4, 3, 3]
        else:
            counts = [10]
        for ci, cf in enumerate(cfg["clean_files"][:len(counts)]):
            cfg_one = dict(cfg, clean_files=[cf])
            full = load_full(cfg_one, "clean")
            for i in range(counts[ci]):
                rng = np.random.default_rng(
                    seed_for(name, "clean", ci, i))
                b = sample_batch(full, SAMPLE_N, rng)
                r1 = evaluate_m1(b, profile, cfg, len(full))
                rg = evaluate_gx(b, bundle, len(full))
                rows.append({
                    "dataset": name, "kind": "clean", "fault": "none",
                    "severity": "-", "rep": len(rows),
                    "gx_verdict": int(rg["verdict"]),
                    "m1_verdict": int(r1["verdict"]),
                    "agree": int(rg["verdict"] == r1["verdict"]),
                    "gx_failed_expectations":
                        ";".join(rg["failed_expectations"]),
                    "notes": ("m1_failed=" + ";".join(r1["failed_checks"]) +
                              f";gx_rt={rg['runtime_s']:.2f}s"
                              f";m1_rt={r1['runtime_s']:.2f}s"),
                })
                del b
            del full
            gc.collect()
        print(f"[{name}/clean] done ({time.time()-t0:.0f}s elapsed)",
              flush=True)
    else:
        raise ValueError(mode)

    write_rows(rows)
    print(f"[{name}/{mode}] wrote {len(rows)} rows -> {OUT} "
          f"in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
