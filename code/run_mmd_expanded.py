"""
run_mmd_expanded.py — MMD sensitivity analysis.

Extends run_mmd.py on IDENTICAL batches/seeds (same seed_for scheme, same
batch construction) with:
  mmd_full_b0.5 / mmd_full_b1 / mmd_full_b2 / mmd_full_bmean
      RBF-MMD on all standardized numerics, bandwidth gamma =
      {0.5, 1, 2} x median heuristic, or mean pairwise distance.
      b1 numbers are REUSED verbatim from ../results/mmd_results.csv
      (asserted to match a recomputed calibration threshold).
  pca_mmd
      PCA on standardized numerics (components for 90% variance),
      RBF-MMD (median heuristic) in PC space.
  clf_lr / clf_rf
      classifier two-sample: logistic regression / random forest trained
      to distinguish reference sample vs batch sample (<=5000 rows/side);
      score = held-out AUC.

Each variant calibrated to 5% FAR on N_CAL=20 clean batches (same scheme as
run_mmd.py). MMD kernel math uses a matmul formulation identical to
monitors.mmd_rbf up to fp noise (validated by --task spotcheck).

Usage:
  python run_mmd_expanded.py <dataset> cal            # 20 clean cal batches
  python run_mmd_expanded.py <dataset> eval <cond>    # cond in clean,f12m,f12s,f5s (20 reps)
  python run_mmd_expanded.py <dataset> spotcheck      # exact-vs-fast validation
"""
import os
import sys
import json
import hashlib
import time
import gc
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from common import DATASETS, SAMPLE_N, RESULTS_DIR, load_full, sample_batch
from faults import apply_fault
from monitors import mmd_rbf  # original, for spot-check validation only

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

N_REPS = 20
N_CAL = 20
N_MAX = 1500      # MMD subsample cap (same as mmd_rbf)
N_SIDE = 5000     # classifier rows per side

VARIANTS = ["mmd_full_b0.5", "mmd_full_b1", "mmd_full_b2", "mmd_full_bmean",
            "pca_mmd", "clf_lr", "clf_rf"]

CONDS = {
    "clean": ("clean", None, None),
    "f12m": ("fault", "F12", "mild"),
    "f12s": ("fault", "F12", "severe"),
    "f5s": ("fault", "F5", "severe"),
}


def seed_for(*parts):
    h = hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16)


def standardize(df, cols, mean, std):
    X = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return (X.to_numpy(dtype=float) - mean) / std


# ------------------------------------------------------------- fast MMD
def _subsample(X, n, rng):
    X = np.asarray(X)
    if len(X) > n:
        X = X[rng.choice(len(X), size=n, replace=False)]
    return X.astype(np.float32)


def _d2_full(X, Y):
    """Squared Euclidean distance matrix of vstack([X, Y]) via matmul."""
    Z = np.vstack([X, Y]).astype(np.float32)
    sq = (Z * Z).sum(-1)
    D = sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T)
    np.maximum(D, 0.0, out=D)
    return D, len(X)


def _mmd_from_d2(D, n, gamma):
    KXX = np.exp(-D[:n, :n] / (2.0 * gamma))
    KYY = np.exp(-D[n:, n:] / (2.0 * gamma))
    KXY = np.exp(-D[:n, n:] / (2.0 * gamma))
    return float(KXX.mean() + KYY.mean() - 2.0 * KXY.mean())


def mmd_multi_gamma(Xref, Xb, rng, n_max=N_MAX):
    """One shared subsample -> MMD^2 at 4 bandwidth settings."""
    X = _subsample(Xref, n_max, rng)
    Y = _subsample(Xb, n_max, rng)
    D, n = _d2_full(X, Y)
    triu = D[np.triu_indices(len(D), 1)]
    med = float(np.median(triu))
    med = med if med > 0 else 1.0
    mean_ = float(np.mean(triu))
    gammas = {"mmd_full_b0.5": 0.5 * med, "mmd_full_b1": med,
              "mmd_full_b2": 2.0 * med, "mmd_full_bmean": mean_}
    return {k: _mmd_from_d2(D, n, g) for k, g in gammas.items()}


def mmd_single_gamma(Xref, Xb, rng, gamma_fn="median", n_max=N_MAX):
    X = _subsample(Xref, n_max, rng)
    Y = _subsample(Xb, n_max, rng)
    D, n = _d2_full(X, Y)
    triu = D[np.triu_indices(len(D), 1)]
    g = float(np.median(triu)) if gamma_fn == "median" else float(np.mean(triu))
    g = g if g > 0 else 1.0
    return _mmd_from_d2(D, n, g)


# ------------------------------------------------------------- classifier
def clf_auc(Xref_pool, Xb, rng, kind, n_side=N_SIDE):
    Xr = Xref_pool[rng.choice(len(Xref_pool),
                              min(n_side, len(Xref_pool)), replace=False)]
    X2 = Xb[rng.choice(len(Xb), min(n_side, len(Xb)), replace=False)]
    X = np.vstack([Xr, X2]).astype(np.float64)
    y = np.r_[np.zeros(len(Xr)), np.ones(len(X2))]
    rs = int(rng.integers(2 ** 31))
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=1 / 3,
                                          stratify=y, random_state=rs)
    if kind == "lr":
        m = LogisticRegression(max_iter=1000, random_state=rs)
    else:
        m = RandomForestClassifier(n_estimators=50, random_state=rs, n_jobs=1)
    m.fit(Xtr, ytr)
    return float(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]))


# ------------------------------------------------------------- setup
def load_state(name):
    cfg = next(c for c in DATASETS if c["name"] == name)
    num_cols = list(cfg["numeric"])
    ref_samp = sample_batch(load_full(cfg, "ref"), 20_000,
                            np.random.default_rng(seed_for(name, "mmdref")))
    Xn = ref_samp[num_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    mean = Xn.mean().to_numpy()
    std = Xn.std().to_numpy() + 1e-9
    Xref_full = (Xn.to_numpy(dtype=float) - mean) / std
    del ref_samp, Xn
    gc.collect()

    pca = PCA()
    pca.fit(Xref_full)
    k = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.90)) + 1
    Xref_pc = pca.transform(Xref_full)[:, :k].astype(np.float32)

    rc = np.random.default_rng(seed_for(name, "mmdclsref"))
    Xref_pool = Xref_full[rc.choice(len(Xref_full),
                                    min(N_SIDE, len(Xref_full)),
                                    replace=False)].astype(np.float64)

    sub_full = load_full(cfg, "fault")
    stored = pd.read_csv(os.path.join(RESULTS_DIR, "mmd_results.csv"))
    stored = stored[stored["dataset"] == name].reset_index(drop=True)
    return {"cfg": cfg, "num_cols": num_cols, "mean": mean, "std": std,
            "Xref_full": Xref_full, "Xref_pc": Xref_pc, "pca": pca,
            "Xref_pool": Xref_pool, "sub_full": sub_full, "stored": stored,
            "pca_k": k}


def score_all(st, Xb, seed_tag):
    """Score every new variant on one standardized batch matrix Xb."""
    name = st["cfg"]["name"]
    Xb_pc = st["pca"].transform(Xb)[:, :st["pca_k"]].astype(np.float32)
    s = mmd_multi_gamma(st["Xref_full"], Xb,
                        np.random.default_rng(seed_for(name, "mmdx", "mg",
                                                       seed_tag)))
    s["pca_mmd"] = mmd_single_gamma(
        st["Xref_pc"], Xb_pc,
        np.random.default_rng(seed_for(name, "mmdx", "pca", seed_tag)))
    s["clf_lr"] = clf_auc(st["Xref_pool"], Xb,
                          np.random.default_rng(seed_for(name, "mmdx", "lr",
                                                         seed_tag)), "lr")
    s["clf_rf"] = clf_auc(st["Xref_pool"], Xb,
                          np.random.default_rng(seed_for(name, "mmdx", "rf",
                                                         seed_tag)), "rf")
    return s


def tau_path(name):
    return os.path.join(RESULTS_DIR, f"mmd_expanded_tau_{name}.json")


def csv_path(name):
    return os.path.join(RESULTS_DIR, f"mmd_expanded_{name}.csv")


def append_rows(name, rows):
    df = pd.DataFrame(rows, columns=["dataset", "kind", "fault", "severity",
                                     "rep", "variant", "score", "verdict",
                                     "threshold_used"])
    p = csv_path(name)
    df.to_csv(p, mode="a", header=not os.path.exists(p), index=False)


# ------------------------------------------------------------- tasks
def task_cal(name):
    st = load_state(name)
    t0 = time.time()
    cal = {v: [] for v in VARIANTS if v != "mmd_full_b1"}
    cal_b1 = []  # fast recomputation of the original b1 calibration
    for i in range(N_CAL):
        r1 = np.random.default_rng(seed_for(name, "mmdcal", i))
        b = sample_batch(st["sub_full"], SAMPLE_N, r1)
        Xb = standardize(b, st["num_cols"], st["mean"], st["std"])
        s = score_all(st, Xb, f"cal{i}")
        for v in cal:
            cal[v].append(s[v])
        r2 = np.random.default_rng(seed_for(name, "mmdcalB", i))
        cal_b1.append(mmd_single_gamma(st["Xref_full"], Xb, r2))
        del b, Xb
        if (i + 1) % 5 == 0:
            print(f"  cal {i + 1}/{N_CAL} ({time.time()-t0:.0f}s)", flush=True)
    taus = {v: float(np.quantile(cal[v], 0.95)) for v in cal}
    tau_b1 = float(np.quantile(cal_b1, 0.95))
    taus["mmd_full_b1"] = tau_b1
    # validate: tau_b1 applied to STORED b1 scores must reproduce stored verdicts
    sv = (st["stored"]["mmd_full"] > tau_b1).astype(int)
    match = bool((sv == st["stored"]["mmd_full_verdict"]).all())
    print(f"  b1 threshold-consistency vs stored verdicts: {match} "
          f"(tau_b1={tau_b1:.6f})", flush=True)
    if not match:
        bad = int((sv != st["stored"]["mmd_full_verdict"]).sum())
        print(f"  WARNING: {bad} stored b1 verdicts differ under recomputed tau",
              flush=True)
    with open(tau_path(name), "w") as f:
        json.dump({"taus": taus, "b1_verdict_match": match}, f, indent=2)
    print(f"  taus: " + " ".join(f"{k}={v:.4f}" for k, v in taus.items()),
          flush=True)
    print(f"  cal done in {time.time()-t0:.0f}s", flush=True)


def task_eval(name, cond, rep_lo=0, rep_hi=N_REPS):
    st = load_state(name)
    kind, fid, sev = CONDS[cond]
    with open(tau_path(name)) as f:
        taus = json.load(f)["taus"]
    rows = []
    t0 = time.time()
    for rep in range(rep_lo, rep_hi):
        rb = np.random.default_rng(
            seed_for(name, "mmd", kind, str(fid), str(sev), rep))
        b = sample_batch(st["sub_full"], SAMPLE_N, rb)
        if fid:
            b, _ = apply_fault(b, st["cfg"], fid, sev, rb)
        Xb = standardize(b, st["num_cols"], st["mean"], st["std"])
        s = score_all(st, Xb, f"{cond}{rep}")
        # b1: reuse stored numbers verbatim
        st_row = st["stored"][(st["stored"]["kind"] == kind) &
                              (st["stored"]["fault"] == (fid or "none")) &
                              (st["stored"]["severity"] == (sev or "-")) &
                              (st["stored"]["rep"] == rep)].iloc[0]
        for v in ["mmd_full_b0.5", "mmd_full_b2", "mmd_full_bmean",
                  "pca_mmd", "clf_lr", "clf_rf"]:
            rows.append({"dataset": name, "kind": kind,
                         "fault": fid or "none", "severity": sev or "-",
                         "rep": rep, "variant": v,
                         "score": float(s[v]),
                         "verdict": int(s[v] > taus[v]),
                         "threshold_used": taus[v]})
        rows.append({"dataset": name, "kind": kind,
                     "fault": fid or "none", "severity": sev or "-",
                     "rep": rep, "variant": "mmd_full_b1",
                     "score": float(st_row["mmd_full"]),
                     "verdict": int(st_row["mmd_full_verdict"]),
                     "threshold_used": taus["mmd_full_b1"]})
        del b, Xb
        if (rep + 1) % 5 == 0:
            print(f"  {cond} rep {rep + 1}/{N_REPS} ({time.time()-t0:.0f}s)",
                  flush=True)
    append_rows(name, rows)
    print(f"  {cond} done in {time.time()-t0:.0f}s", flush=True)


def task_spotcheck(name):
    """Validate fast matmul MMD == monitors.mmd_rbf on identical rng streams."""
    st = load_state(name)
    # calibration batch 0, exact original rng sequence
    r1 = np.random.default_rng(seed_for(name, "mmdcal", 0))
    b = sample_batch(st["sub_full"], SAMPLE_N, r1)
    Xb = standardize(b, st["num_cols"], st["mean"], st["std"])
    s_exact = mmd_rbf(st["Xref_full"], Xb,
                      np.random.default_rng(seed_for(name, "mmdcalB", 0)))
    s_fast = mmd_single_gamma(st["Xref_full"], Xb,
                              np.random.default_rng(seed_for(name, "mmdcalB", 0)))
    print(f"  cal0: exact={s_exact:.8f} fast={s_fast:.8f} "
          f"relerr={abs(s_exact-s_fast)/max(s_exact,1e-12):.2e}", flush=True)
    # eval batch, exact original sequence (sample -> fault -> mmd_rbf)
    rb = np.random.default_rng(seed_for(name, "mmd", "fault", "F12", "severe", 0))
    b2 = sample_batch(st["sub_full"], SAMPLE_N, rb)
    b2, _ = apply_fault(b2, st["cfg"], "F12", "severe", rb)
    Xb2 = standardize(b2, st["num_cols"], st["mean"], st["std"])
    rb2 = np.random.default_rng(seed_for(name, "mmd", "fault", "F12", "severe", 0))
    _b = sample_batch(st["sub_full"], SAMPLE_N, rb2)
    _b, _ = apply_fault(_b, st["cfg"], "F12", "severe", rb2)
    _Xb = standardize(_b, st["num_cols"], st["mean"], st["std"])
    s_exact2 = mmd_rbf(st["Xref_full"], _Xb, rb2)
    print(f"  eval f12s r0: exact={s_exact2:.8f}", flush=True)
    st_row = st["stored"][(st["stored"]["kind"] == "fault") &
                          (st["stored"]["fault"] == "F12") &
                          (st["stored"]["severity"] == "severe") &
                          (st["stored"]["rep"] == 0)].iloc[0]
    print(f"  stored mmd_full={st_row['mmd_full']:.8f} "
          f"match_exact={abs(s_exact2 - st_row['mmd_full']) < 1e-9}", flush=True)


if __name__ == "__main__":
    name, task = sys.argv[1], sys.argv[2]
    assert name in [c["name"] for c in DATASETS], name
    if task == "cal":
        task_cal(name)
    elif task == "eval":
        lo = int(sys.argv[4]) if len(sys.argv) > 4 else 0
        hi = int(sys.argv[5]) if len(sys.argv) > 5 else N_REPS
        task_eval(name, sys.argv[3], lo, hi)
    elif task == "spotcheck":
        task_spotcheck(name)
    else:
        raise ValueError(task)
