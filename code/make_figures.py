"""
make_figures.py — analysis + figures for the paper.

Reads: ../results/results_nyc_taxi.csv, ../results/results_citibike.csv,
       ../results/latency_results.csv, ../results/mmd_results.csv
Writes: ../figures/*.png and ../results/results_summary.md (numbers for the paper).
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

from common import RESULTS_DIR, FIG_DIR
from faults import FAULT_INFO

plt.rcParams.update({"font.size": 10, "figure.dpi": 150,
                     "axes.spines.top": False, "axes.spines.right": False})
COLORS = {"M1": "#2a6fbf", "M2": "#d95f02", "M3": "#1b9e57"}
MONITORS = ["M1", "M2", "M3"]
FAULT_ORDER = [f"F{i}" for i in range(1, 13)]


def wilson(p, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - m) / d, (c + m) / d


def mcnemar(a_correct, b_correct):
    """McNemar's test: does classifier B beat A on paired outcomes?"""
    a = np.asarray(a_correct, bool)
    b = np.asarray(b_correct, bool)
    n10 = int((~a & b).sum())    # A wrong, B right
    n01 = int((a & ~b).sum())    # A right, B wrong
    if n10 + n01 == 0:
        return 1.0
    chi2 = (abs(n10 - n01) - 1) ** 2 / (n10 + n01)
    from math import erf
    # chi2(1) survival via normal approx: p = 2*(1-Phi(sqrt(chi2)))
    x = np.sqrt(chi2)
    p = 2 * (1 - 0.5 * (1 + erf(x / np.sqrt(2))))
    return n10, n01, p


def load_all():
    dfs = []
    for ds in ["nyc_taxi", "citibike"]:
        p = os.path.join(RESULTS_DIR, f"results_{ds}.csv")
        if os.path.exists(p):
            dfs.append(pd.read_csv(p))
    return pd.concat(dfs, ignore_index=True) if dfs else None


def load_taus():
    """Parse calibrated M2 thresholds from the benchmark log."""
    import re
    taus = {}
    lp = os.path.join(RESULTS_DIR, "benchmark_log.txt")
    cur = None
    if os.path.exists(lp):
        for line in open(lp):
            m = re.search(r"===== dataset (\w+)", line)
            if m:
                cur = m.group(1)
            m = re.search(r"tau calibrated: ([0-9.]+)", line)
            if m and cur:
                taus[cur] = float(m.group(1))
    return taus


def main():
    df = load_all()
    assert df is not None, "no benchmark results found"
    md = ["# Results summary (auto-generated)\n"]

    # ------------------------------------------------ overall metrics
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    summary_rows = []
    for ax, ds in zip(axes, ["nyc_taxi", "citibike"]):
        d = df[df.dataset == ds]
        xs, vals, errs = [], [], []
        for mon in MONITORS:
            m = d[d.monitor == mon]
            tp = int(((m.kind == "fault") & (m.verdict == 1)).sum())
            fp = int(((m.kind == "clean") & (m.verdict == 1)).sum())
            fn = int(((m.kind == "fault") & (m.verdict == 0)).sum())
            tn = int(((m.kind == "clean") & (m.verdict == 0)).sum())
            prec = tp / (tp + fp) if tp + fp else 0
            rec = tp / (tp + fn) if tp + fn else 0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
            far = fp / (fp + tn) if fp + tn else 0
            lo, hi = wilson(rec, tp + fn)
            summary_rows.append(
                dict(dataset=ds, monitor=mon, precision=prec, recall=rec,
                     f1=f1, far=far, rec_lo=lo, rec_hi=hi,
                     n_fault=tp + fn, n_clean=fp + tn))
            for j, (lab, v) in enumerate(
                    [("Precision", prec), ("Recall", rec),
                     ("F1", f1), ("False-alarm", far)]):
                xs.append(f"{mon}\n{lab}")
                vals.append(v)
                errs.append(0)
        x = np.arange(len(xs))
        bars = ax.bar(x, vals, color=[COLORS[xs[i].split("\n")[0]]
                                     for i in range(len(xs))])
        ax.set_xticks(x, xs, fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_title("NYC Taxi" if ds == "nyc_taxi" else "Citi Bike")
        ax.set_ylabel("Score")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015,
                    f"{v:.2f}", ha="center", fontsize=7)
    fig.suptitle("Overall detection performance and false-alarm rate")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_overall.png"))
    plt.close(fig)

    summ = pd.DataFrame(summary_rows)
    md.append("## Overall metrics\n")
    md.append(summ.to_markdown(index=False, floatfmt=".3f"))

    # McNemar M3 vs M1 / M2 (correctness on every batch)
    md.append("\n## McNemar paired tests (M3 vs baselines)\n")
    for ds in ["nyc_taxi", "citibike"]:
        d = df[df.dataset == ds]
        piv = d.pivot_table(index=["kind", "fault", "severity", "rep"],
                            columns="monitor", values="verdict")
        truth = (piv.index.get_level_values("kind") == "fault").astype(int)
        line = f"- {ds}: "
        for base in ["M1", "M2"]:
            a_ok = (piv[base].to_numpy() == truth)
            b_ok = (piv["M3"].to_numpy() == truth)
            n10, n01, p = mcnemar(a_ok, b_ok)
            line += (f"M3 vs {base}: discordant +{n10}/-{n01}, p={p:.2e}; ")
        md.append(line)

    # ------------------------------------------------ per-fault recall
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharey=True)
    per_fault = []
    for ax, ds in zip(axes, ["nyc_taxi", "citibike"]):
        d = df[(df.dataset == ds) & (df.kind == "fault")]
        x = np.arange(len(FAULT_ORDER))
        w = 0.25
        for i, mon in enumerate(MONITORS):
            rs, lo_e, hi_e = [], [], []
            for f in FAULT_ORDER:
                m = d[(d.monitor == mon) & (d.fault == f)]
                r = m.verdict.mean()
                lo, hi = wilson(r, len(m))
                rs.append(r)
                lo_e.append(r - lo)
                hi_e.append(hi - r)
                per_fault.append(dict(dataset=ds, monitor=mon, fault=f,
                                      recall=r, lo=lo, hi=hi, n=len(m)))
            ax.bar(x + (i - 1) * w, rs, w, yerr=[lo_e, hi_e],
                   label=mon, color=COLORS[mon], capsize=2, error_kw={"lw": 0.8})
        ax.set_xticks(x, [f"{f}\n{FAULT_INFO[f][:18]}" for f in FAULT_ORDER],
                      fontsize=7)
        ax.set_ylabel("Recall")
        ax.set_ylim(0, 1.08)
        ax.set_title("NYC Taxi — recall by fault" if ds == "nyc_taxi"
                     else "Citi Bike — recall by fault")
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Per-fault recall (20 reps × 2 severities; Wilson 95% CI)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_recall_by_fault.png"))
    plt.close(fig)
    pf = pd.DataFrame(per_fault)
    md.append("\n## Per-fault recall\n")
    md.append(pf.pivot_table(index=["dataset", "fault"],
                             columns="monitor",
                             values="recall").round(3).to_markdown())

    # ------------------------------------------------ severity split
    sev = df[df.kind == "fault"].groupby(
        ["dataset", "monitor", "severity"]).verdict.mean().unstack()
    md.append("\n## Recall by severity\n")
    md.append(sev.round(3).to_markdown())

    # ------------------------------------------------ runtime
    rt = df.groupby(["dataset", "monitor"]).runtime_s.agg(["mean", "std"])
    md.append("\n## Runtime per batch (s)\n")
    md.append(rt.round(3).to_markdown())
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(MONITORS))
    w = 0.35
    for i, ds in enumerate(["nyc_taxi", "citibike"]):
        v = [rt.loc[(ds, m), "mean"] for m in MONITORS]
        ax.bar(x + (i - 0.5) * w, v, w,
               label="NYC Taxi" if ds == "nyc_taxi" else "Citi Bike")
    ax.set_xticks(x, MONITORS)
    ax.set_ylabel("Seconds per batch")
    ax.set_title("Monitor runtime per 200k-row batch")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig6_runtime.png"))
    plt.close(fig)

    # ------------------------------------------------ threshold sweep (M2)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, ds in zip(axes, ["nyc_taxi", "citibike"]):
        m = df[(df.dataset == ds) & (df.monitor == "M2")]
        s_fault = m[m.kind == "fault"].score.to_numpy()
        s_clean = m[m.kind == "clean"].score.to_numpy()
        taus = np.quantile(np.concatenate([s_fault, s_clean]),
                           np.linspace(0, 1, 60))
        f1s, fars = [], []
        for t in taus:
            tp = (s_fault > t).sum()
            fp = (s_clean > t).sum()
            fn = (s_fault <= t).sum()
            prec = tp / (tp + fp) if tp + fp else 1
            rec = tp / (tp + fn) if tp + fn else 0
            f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0)
            fars.append(fp / len(s_clean))
        ax.plot(fars, f1s, color=COLORS["M2"], lw=2)
        ax.set_xlabel("False-alarm rate")
        ax.set_ylabel("F1")
        ax.set_title("NYC Taxi" if ds == "nyc_taxi" else "Citi Bike")
        ax.set_xlim(0, max(fars) * 1.05 + 0.01)
        ax.set_ylim(0, 1.05)
    fig.suptitle("M2 operating curve: F1 vs false-alarm rate (threshold sweep)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig5_threshold.png"))
    plt.close(fig)

    # ------------------------------------------------ score distributions
    taus = load_taus()
    for ds, title in [("nyc_taxi", "NYC Taxi"), ("citibike", "Citi Bike")]:
        m = df[(df.dataset == ds) & (df.monitor == "M2")]
        fig, ax = plt.subplots(figsize=(12, 4.5))
        groups, labels = [], []
        clean_s = m[m.kind == "clean"].score.to_numpy()
        groups.append(clean_s)
        labels.append("clean")
        for f in FAULT_ORDER:
            groups.append(m[(m.fault == f)].score.to_numpy())
            labels.append(f)
        bp = ax.boxplot(groups, tick_labels=labels, showfliers=False,
                        patch_artist=True)
        for b in bp["boxes"]:
            b.set_facecolor("#dfe9f5")
        if ds in taus:
            ax.axhline(taus[ds], color="red", ls="--", lw=1,
                       label=f"calibrated τ = {taus[ds]:.3f} (5% FAR target)")
        ax.set_ylabel("M2 drift score")
        ax.set_title(f"{title}: M2 score distribution, clean vs faults")
        ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, f"fig4_scores_{ds}.png"))
        plt.close(fig)

    # ------------------------------------------------ latency
    lp = os.path.join(RESULTS_DIR, "latency_results.csv")
    if os.path.exists(lp):
        lat = pd.read_csv(lp)
        det = lat[lat.metric == "batches_to_detection"]
        # fraction of runs detected within the 6-batch fault window
        frac = det.groupby(["dataset", "fault", "monitor"]).value.apply(
            lambda s: (s <= 6).mean()).reset_index()
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        for ax, ds in zip(axes, ["nyc_taxi", "citibike"]):
            d = frac[frac.dataset == ds]
            faults = sorted(d.fault.unique())
            x = np.arange(len(faults))
            w = 0.26
            for i, mon in enumerate(MONITORS):
                v = [d[(d.fault == f) & (d.monitor == mon)].value.iloc[0]
                     if len(d[(d.fault == f) & (d.monitor == mon)]) else 0
                     for f in faults]
                ax.bar(x + (i - 1) * w, v, w, label=mon, color=COLORS[mon])
            ax.set_xticks(x, [f"{f}\n{FAULT_INFO[f][:20]}" for f in faults],
                          fontsize=8)
            ax.set_ylim(0, 1.08)
            ax.set_ylabel("Fraction of runs detected")
            ax.set_title("NYC Taxi" if ds == "nyc_taxi" else "Citi Bike")
            ax.legend(frameon=False, fontsize=9)
        fig.suptitle("Detection reliability: fraction of 6-run streams in "
                     "which a persistent fault is flagged within 6 batches")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "fig3_latency.png"))
        plt.close(fig)
        md.append("\n## Detection latency\n")
        md.append("Fraction detected within 6-batch window (6 runs each):\n")
        md.append(frac.pivot_table(index=["dataset", "fault"],
                                   columns="monitor",
                                   values="value").round(2).to_markdown())
        n_pre = int((lat.metric == "prefix_false_alarm").sum())
        md.append(f"\nClean-prefix false alarms: {n_pre} over "
                  f"{int((lat.metric=='batches_to_detection').sum()/3)} "
                  f"streams.\n")

    # ------------------------------------------------ MMD
    mp = os.path.join(RESULTS_DIR, "mmd_results.csv")
    if os.path.exists(mp):
        mmd = pd.read_csv(mp)
        md.append("\n## MMD (M2-mv) vs univariate M2 on F12\n")
        tab = mmd.groupby(["dataset", "fault", "severity"])[
            ["mmd_full_verdict", "mmd_pair_verdict", "m2_verdict"]].mean()
        md.append(tab.round(3).to_markdown())
        md.append("\nClean FAR: " + str(
            mmd[mmd.kind == "clean"].groupby("dataset")[
                ["mmd_full_verdict", "mmd_pair_verdict", "m2_verdict"]]
            .mean().round(3).to_dict()))
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        for ax, ds in zip(axes, ["nyc_taxi", "citibike"]):
            d = mmd[mmd.dataset == ds]
            cats = [("F12 mild", ("F12", "mild")),
                    ("F12 severe", ("F12", "severe")),
                    ("F5 sev (ctrl)", ("F5", "severe"))]
            x = np.arange(len(cats))
            w = 0.26
            for i, (lab, col) in enumerate(
                    [("MMD full-joint", "mmd_full_verdict"),
                     ("MMD pairwise", "mmd_pair_verdict"),
                     ("M2 univariate", "m2_verdict")]):
                v = [d[(d.fault == f) & (d.severity == s)][col].mean()
                     for _, (f, s) in cats]
                ax.bar(x + (i - 1) * w, v, w, label=lab,
                       color=["#6a3d9a", "#1b9e57", COLORS["M2"]][i])
            ax.set_xticks(x, [c[0] for c in cats], fontsize=9)
            ax.set_ylim(0, 1.08)
            ax.set_ylabel("Recall")
            ax.set_title("NYC Taxi" if ds == "nyc_taxi" else "Citi Bike")
            ax.legend(frameon=False, fontsize=8)
        fig.suptitle("Silent correlation faults (F12): multivariate vs "
                     "univariate detection")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "fig7_mmd.png"))
        plt.close(fig)

    with open(os.path.join(RESULTS_DIR, "results_summary.md"), "w") as f:
        f.write("\n".join(md))
    print("wrote results_summary.md + figures")


if __name__ == "__main__":
    main()
