"""
run_benchmark.py — main fault-injection benchmark.

Per dataset:
  1. reference profile from January batch
  2. calibrate M2 threshold tau on 30 clean batches (substrate month)
  3. fault runs: 12 faults x 2 severities x 20 reps  (substrate month)
  4. clean controls: 60 batches (all clean months)

Each batch is evaluated by M1, M2, M3 (M3 derived from M1+M2 verdicts).
Writes ../results/results_<dataset>.csv
(run log: ../results/benchmark_log.txt).
"""
import os
import sys
import time
import gc
import hashlib
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from common import (DATASETS, SAMPLE_N, N_REPS, N_CLEAN, RESULTS_DIR,
                    load_full, sample_batch, compute_profile)
from faults import FAULT_INFO, SEVERITIES, apply_fault
from monitors import evaluate_m1, evaluate_m2, attach_ref_samples

CAL_REPS = 30
TARGET_FAR = 0.05

logf = open(os.path.join(RESULTS_DIR, "benchmark_log.txt"), "a")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    logf.write(line + "\n")
    logf.flush()


def seed_for(*parts):
    h = hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16)


def eval_batch(batch, profile, cfg, n_rows_full, tau, rng):
    r1 = evaluate_m1(batch, profile, cfg, n_rows_full)
    r2 = evaluate_m2(batch, profile, cfg, tau, rng)
    m3_verdict = r1["verdict"] or r2["verdict"]
    m3_score = max(r1["score"], r2["score"])
    return [
        ("M1", r1["verdict"], r1["score"], r1["runtime_s"],
         ";".join(r1["failed_checks"])),
        ("M2", r2["verdict"], r2["score"], r2["runtime_s"],
         ",".join(r2["top_columns"])),
        ("M3", m3_verdict, m3_score, r1["runtime_s"] + r2["runtime_s"],
         ("gates:" + ";".join(r1["failed_checks"]) +
          "|drift:" + ",".join(r2["top_columns"]))),
    ]


def main():
    t_start = time.time()
    for cfg in DATASETS:
        name = cfg["name"]
        log(f"===== dataset {name} =====")
        out_path = os.path.join(RESULTS_DIR, f"results_{name}.csv")
        rows = []

        # ---- 1. reference profile (January) ----
        log("loading reference batch...")
        ref_full = load_full(cfg, "ref")
        n_ref_full = len(ref_full)
        ref_sample = sample_batch(ref_full, SAMPLE_N,
                                  np.random.default_rng(seed_for(name, "ref")))
        profile = compute_profile(ref_full, cfg)
        attach_ref_samples(profile, ref_sample, cfg,
                           np.random.default_rng(seed_for(name, "refattach")))
        del ref_full, ref_sample
        gc.collect()
        log(f"reference profile done (n_full={n_ref_full})")

        # ---- 2. substrate (February) ----
        log("loading fault substrate...")
        sub_full = load_full(cfg, "fault")
        n_sub_full = len(sub_full)
        log(f"substrate rows: {n_sub_full}")

        # ---- 3. calibrate tau on clean batches ----
        log("calibrating M2 threshold...")
        cal_scores = []
        for i in range(CAL_REPS):
            rng = np.random.default_rng(seed_for(name, "cal", i))
            b = sample_batch(sub_full, SAMPLE_N, rng)
            r2 = evaluate_m2(b, profile, cfg, tau=2.0, rng=rng)
            cal_scores.append(r2["score"])
            del b
        tau = float(np.quantile(cal_scores, 1 - TARGET_FAR))
        log(f"tau calibrated: {tau:.4f} "
            f"(cal score p50={np.median(cal_scores):.3f} "
            f"p95={np.quantile(cal_scores, .95):.3f} max={max(cal_scores):.3f})")
        del cal_scores
        gc.collect()

        # ---- 4. fault runs ----
        n_done = 0
        for fid in sorted(FAULT_INFO):
            for sev in SEVERITIES:
                for rep in range(N_REPS):
                    rng = np.random.default_rng(
                        seed_for(name, fid, sev, rep))
                    b = sample_batch(sub_full, SAMPLE_N, rng)
                    b_fault, affected = apply_fault(b, cfg, fid, sev, rng)
                    n_full = (int(n_sub_full * (0.8 if sev == "mild" else 0.5))
                              if fid == "F10" else n_sub_full)
                    for mon, verdict, score, rt, detail in eval_batch(
                            b_fault, profile, cfg, n_full, tau, rng):
                        rows.append({
                            "dataset": name, "kind": "fault", "fault": fid,
                            "severity": sev, "rep": rep, "monitor": mon,
                            "verdict": int(verdict), "score": score,
                            "runtime_s": rt, "detail": detail,
                            "affected": ",".join(affected),
                        })
                    del b, b_fault
                    n_done += 1
                    if n_done % 60 == 0:
                        log(f"  fault progress: {n_done}/"
                            f"{len(FAULT_INFO)*2*N_REPS}")
                gc.collect()
        log(f"fault runs done: {n_done} batches x 3 monitors")

        del sub_full
        gc.collect()

        # ---- 5. clean controls ----
        log("loading clean months...")
        n_per = N_CLEAN // len(cfg["clean_files"])
        rep = 0
        for ci, cf in enumerate(cfg["clean_files"]):
            cfg_one = dict(cfg, clean_files=[cf])
            full = load_full(cfg_one, "clean")
            for i in range(n_per):
                rng = np.random.default_rng(seed_for(name, "clean", ci, i))
                b = sample_batch(full, SAMPLE_N, rng)
                for mon, verdict, score, rt, detail in eval_batch(
                        b, profile, cfg, len(full), tau, rng):
                    rows.append({
                        "dataset": name, "kind": "clean", "fault": "none",
                        "severity": "-", "rep": rep, "monitor": mon,
                        "verdict": int(verdict), "score": score,
                        "runtime_s": rt, "detail": detail, "affected": "",
                    })
                rep += 1
                del b
            del full
            gc.collect()
        log(f"clean controls done: {rep} batches x 3 monitors")

        df = pd.DataFrame(rows)
        df.to_csv(out_path, index=False)
        log(f"saved {out_path} ({len(df)} rows)")

        # quick sanity summary
        for mon in ["M1", "M2", "M3"]:
            d = df[df.monitor == mon]
            far = d[d.kind == "clean"].verdict.mean()
            rec = d[d.kind == "fault"].verdict.mean()
            log(f"  {mon}: overall recall={rec:.3f} FAR={far:.3f}")

    log(f"ALL DONE in {(time.time()-t_start)/60:.1f} min")
    logf.close()


if __name__ == "__main__":
    main()
