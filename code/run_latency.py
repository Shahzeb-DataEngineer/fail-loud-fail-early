"""
run_latency.py — detection-latency experiment.

Streaming replay: K clean batches, then a persistent fault from batch K+1.
Measures batches-to-first-detection per monitor (censored at stream end).
Writes: ../results/latency_results.csv
"""
import os
import time
import gc
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from common import DATASETS, SAMPLE_N, RESULTS_DIR, load_full, sample_batch, compute_profile
from faults import apply_fault
from monitors import evaluate_m1, evaluate_m2, attach_ref_samples

N_RUNS = 6
N_CLEAN_STREAM = 6
N_FAULT_STREAM = 6
FAULTS = [("F1", "severe"), ("F5", "severe"), ("F7", "mild"), ("F9", "mild")]


def seed_for(*parts):
    import hashlib
    h = hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16)


def main():
    rows = []
    for cfg in DATASETS:
        name = cfg["name"]
        print(f"===== {name} =====", flush=True)

        ref_full = load_full(cfg, "ref")
        n_ref = len(ref_full)
        prof = compute_profile(ref_full, cfg)
        rs = sample_batch(ref_full, SAMPLE_N,
                          np.random.default_rng(seed_for(name, "latref")))
        attach_ref_samples(prof, rs, cfg,
                           np.random.default_rng(seed_for(name, "latatt")))
        del ref_full, rs
        gc.collect()

        sub_full = load_full(cfg, "fault")
        n_sub = len(sub_full)

        # calibrate tau (30 clean batches, same as main benchmark)
        cal = []
        for i in range(30):
            b = sample_batch(sub_full, SAMPLE_N,
                             np.random.default_rng(seed_for(name, "latcal", i)))
            cal.append(evaluate_m2(
                b, prof, cfg, 2.0,
                np.random.default_rng(seed_for(name, "latcal2", i)))["score"])
            del b
        tau = float(np.quantile(cal, 0.95))
        print(f"  tau={tau:.4f}", flush=True)

        for fid, sev in FAULTS:
            for run in range(N_RUNS):
                first = {"M1": None, "M2": None, "M3": None}
                for t in range(N_CLEAN_STREAM + N_FAULT_STREAM):
                    rng = np.random.default_rng(
                        seed_for(name, "lat", fid, sev, run, t))
                    b = sample_batch(sub_full, SAMPLE_N, rng)
                    if t >= N_CLEAN_STREAM:
                        b, _ = apply_fault(b, cfg, fid, sev, rng)
                        n_full = (int(n_sub * (0.8 if sev == "mild" else 0.5))
                                  if fid == "F10" else n_sub)
                        r1 = evaluate_m1(b, prof, cfg, n_full)
                        r2 = evaluate_m2(b, prof, cfg, tau, rng)
                        v3 = r1["verdict"] or r2["verdict"]
                        if r1["verdict"] and first["M1"] is None:
                            first["M1"] = t - N_CLEAN_STREAM + 1
                        if r2["verdict"] and first["M2"] is None:
                            first["M2"] = t - N_CLEAN_STREAM + 1
                        if v3 and first["M3"] is None:
                            first["M3"] = t - N_CLEAN_STREAM + 1
                    else:
                        r1 = evaluate_m1(b, prof, cfg, n_sub)
                        r2 = evaluate_m2(b, prof, cfg, tau, rng)
                        if r1["verdict"] or r2["verdict"]:
                            rows.append({"dataset": name, "fault": fid,
                                         "severity": sev, "run": run,
                                         "monitor": "M3",
                                         "metric": "prefix_false_alarm",
                                         "value": t + 1})
                    del b
                for mon, v in first.items():
                    rows.append({"dataset": name, "fault": fid,
                                 "severity": sev, "run": run, "monitor": mon,
                                 "metric": "batches_to_detection",
                                 "value": v if v is not None else 99})
            gc.collect()
            print(f"  {fid}-{sev} done", flush=True)
        del sub_full
        gc.collect()

    pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, "latency_results.csv"),
                              index=False)
    print("saved latency_results.csv")


if __name__ == "__main__":
    main()
