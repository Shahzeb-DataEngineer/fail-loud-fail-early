"""
make_figures_rev.py — figures + summary (three datasets, GX, expanded MMD).

Reads: ../results/results_nyc_taxi.csv, ../results/results_citibike.csv,
       ../results/results_online_retail.csv, ../results/gx_results.csv,
       ../results/mmd_expanded.csv, ../results/mmd_results.csv,
       ../results/latency_results.csv, ../results/cluster_bootstrap.csv
Writes: ../figures/*.png (rev versions), ../results/results_summary_rev.md,
        ../results/per_fault_table.tex (compact LaTeX table fragment)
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
DATASETS = ["nyc_taxi", "citibike", "online_retail"]
DS_TITLES = {"nyc_taxi": "NYC Taxi", "citibike": "Citi Bike",
             "online_retail": "Online Retail"}


def wilson(p, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - m) / d, (c + m) / d


def mcnemar(a_correct, b_correct):
    from math import erf
    a = np.asarray(a_correct, bool)
    b = np.asarray(b_correct, bool)
    n10 = int((~a & b).sum())
    n01 = int((a & ~b).sum())
    if n10 + n01 == 0:
        return n10, n01, 1.0
    chi2 = (abs(n10 - n01) - 1) ** 2 / (n10 + n01)
    x = np.sqrt(chi2)
    p = 2 * (1 - 0.5 * (1 + erf(x / np.sqrt(2))))
    return n10, n01, p


def load_all():
    dfs = []
    for ds in DATASETS:
        p = os.path.join(RESULTS_DIR, f"results_{ds}.csv")
        if os.path.exists(p):
            dfs.append(pd.read_csv(p))
    return pd.concat(dfs, ignore_index=True) if dfs else None


def main():
    df = load_all()
    assert df is not None, "no benchmark results found"
    md = ["# Results summary (auto-generated)\n"]
    md.append("Datasets: nyc_taxi, citibike, online_retail.\n")

    # ------------------------------------------ overall metrics (3 ds)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    summary_rows = []
    for ax, ds in zip(axes, DATASETS):
        d = df[df.dataset == ds]
        xs, vals = [], []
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
            for lab, v in [("Precision", prec), ("Recall", rec),
                           ("F1", f1), ("False-alarm", far)]:
                xs.append(f"{mon}\n{lab}")
                vals.append(v)
        x = np.arange(len(xs))
        bars = ax.bar(x, vals, color=[COLORS[xs[i].split("\n")[0]]
                                     for i in range(len(xs))])
        ax.set_xticks(x, xs, fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.set_title(DS_TITLES[ds])
        if ds == "nyc_taxi":
            ax.set_ylabel("Score")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015,
                    f"{v:.2f}", ha="center", fontsize=6)
    fig.suptitle("Overall detection performance and false-alarm rate "
                 "(3 datasets)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_overall_rev.png"))
    plt.close(fig)

    summ = pd.DataFrame(summary_rows)
    md.append("## Overall metrics\n")
    md.append(summ.to_markdown(index=False, floatfmt=".3f"))

    # ------------------------------------------ McNemar (corrected)
    md.append("\n## McNemar paired tests, M3 vs baselines (recomputed)\n")
    for ds in DATASETS:
        d = df[df.dataset == ds]
        piv = d.pivot_table(index=["kind", "fault", "severity", "rep"],
                            columns="monitor", values="verdict")
        truth = (piv.index.get_level_values("kind") == "fault").astype(int)
        line = f"- {ds}: "
        for base in ["M1", "M2"]:
            a_ok = (piv[base].to_numpy() == truth)
            b_ok = (piv["M3"].to_numpy() == truth)
            n10, n01, p = mcnemar(a_ok, b_ok)
            line += f"M3 vs {base}: discordant +{n10}/-{n01}, p={p:.2e}; "
        md.append(line)

    # ------------------------------------------ per-fault recall (3 ds)
    fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharey=True)
    per_fault = []
    for ax, ds in zip(axes, DATASETS):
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
                   label=mon, color=COLORS[mon], capsize=2,
                   error_kw={"lw": 0.8})
        ax.set_xticks(x, [f"{f}\n{FAULT_INFO[f][:16]}" for f in FAULT_ORDER],
                      fontsize=7)
        ax.set_ylabel("Recall")
        ax.set_ylim(0, 1.08)
        ax.set_title(f"{DS_TITLES[ds]} — recall by fault")
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Per-fault recall (20 reps × 2 severities; Wilson 95% CI)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_recall_by_fault_rev.png"))
    plt.close(fig)
    pf = pd.DataFrame(per_fault)
    md.append("\n## Per-fault recall\n")
    md.append(pf.pivot_table(index=["dataset", "fault"], columns="monitor",
                             values="recall").round(3).to_markdown())

    # ------------------------------------------ compact LaTeX table
    # Pooled-across-datasets per-fault recall for M1/M2/M3
    pf_pool = (df[df.kind == "fault"]
               .groupby(["fault", "monitor"]).verdict.mean().unstack())
    with open(os.path.join(RESULTS_DIR, "per_fault_table.tex"), "w") as f:
        f.write("% Auto-generated compact per-fault summary table "
                "(pooled across 3 datasets).\n")
        f.write("\\begin{tabular}{@{}lccc@{}}\n\\toprule\n")
        f.write("Fault & M1 & M2 & M3 \\\\\n\\midrule\n")
        for flt in FAULT_ORDER:
            r1 = pf_pool.loc[flt, "M1"]
            r2 = pf_pool.loc[flt, "M2"]
            r3 = pf_pool.loc[flt, "M3"]
            f.write(f"{flt} ({FAULT_INFO[flt][:22]}) & {r1:.2f} & {r2:.2f} "
                    f"& {r3:.2f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    md.append("\n## Compact per-fault table (pooled, written to "
              "per_fault_table.tex)\n")
    md.append(pf_pool.round(3).to_markdown())

    # ------------------------------------------ severity split
    sev = df[df.kind == "fault"].groupby(
        ["dataset", "monitor", "severity"]).verdict.mean().unstack()
    md.append("\n## Recall by severity\n")
    md.append(sev.round(3).to_markdown())

    # ------------------------------------------ runtime
    rt = df.groupby(["dataset", "monitor"]).runtime_s.agg(["mean", "std"])
    md.append("\n## Runtime per batch (s)\n")
    md.append(rt.round(3).to_markdown())

    # ------------------------------------------ GX supplementary
    gp = os.path.join(RESULTS_DIR, "gx_results.csv")
    if os.path.exists(gp):
        gx = pd.read_csv(gp)
        md.append("\n## Great Expectations vs M1 (supplementary)\n")
        md.append(f"Verdict agreement: {gx.agree.mean():.3f} "
                  f"({int(gx.agree.sum())}/{len(gx)})\n")
        tab = gx.groupby(["dataset", "fault", "severity"]).agree.mean()
        md.append(tab.round(3).to_markdown())
        md.append("\nGX runtime vs M1 (median s/batch, parsed from notes):\n")
        import re
        def _rt(s, key):
            m = re.search(key + r"=([0-9.]+)s", str(s))
            return float(m.group(1)) if m else float("nan")
        gx["gx_rt_s"] = gx.notes.apply(lambda s: _rt(s, "gx_rt"))
        gx["m1_rt_s"] = gx.notes.apply(lambda s: _rt(s, "m1_rt"))
        md.append(gx.groupby("dataset")[["gx_rt_s", "m1_rt_s"]].median()
                  .round(3).to_markdown())
        # runtime comparison figure
        fig, ax = plt.subplots(figsize=(7, 4))
        x = np.arange(2)
        w = 0.35
        med = gx.groupby("dataset")[["m1_rt_s", "gx_rt_s"]].median()
        ax.bar(x - w / 2, med["m1_rt_s"], w, label="M1 (custom)",
               color=COLORS["M1"])
        ax.bar(x + w / 2, med["gx_rt_s"], w, label="Great Expectations",
               color="#7b3294")
        ax.set_xticks(x, ["NYC Taxi", "Citi Bike"])
        ax.set_ylabel("Median seconds per batch")
        ax.set_title("Runtime: custom rule monitor vs real Great Expectations")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "fig8_gx_runtime.png"))
        plt.close(fig)

    # ------------------------------------------ MMD expanded
    mp = os.path.join(RESULTS_DIR, "mmd_expanded.csv")
    if os.path.exists(mp):
        mmx = pd.read_csv(mp)
        md.append("\n## MMD expanded variants (F12 + F5 control)\n")
        tab = mmx.groupby(["dataset", "fault", "severity",
                           "variant"]).verdict.mean().unstack("variant")
        md.append(tab.round(3).to_markdown())
        md.append("\nClean FAR per variant:\n")
        md.append(mmx[mmx.kind == "clean"].groupby(["dataset", "variant"])
                  .verdict.mean().unstack("variant").round(3).to_markdown())
        # expanded MMD figure: F12 recall by variant
        variants = ["mmd_full_b1", "mmd_full_b0.5", "mmd_full_b2",
                    "pca_mmd", "clf_lr", "clf_rf", "m2"]
        vlabels = {"mmd_full_b1": "MMD full (1×)", "mmd_full_b0.5": "MMD (0.5×)",
                   "mmd_full_b2": "MMD (2×)", "pca_mmd": "PCA+MMD",
                   "clf_lr": "Clf LR", "clf_rf": "Clf RF", "m2": "M2 univ."}
        # m2 verdicts from mmd_results.csv for the same conditions
        m2p = os.path.join(RESULTS_DIR, "mmd_results.csv")
        m2d = pd.read_csv(m2p) if os.path.exists(m2p) else None
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
        for ax, ds in zip(axes, ["nyc_taxi", "citibike"]):
            d = mmx[mmx.dataset == ds]
            cats = [(("F12", "mild"), "F12 mild"), (("F12", "severe"),
                                                    "F12 severe")]
            x = np.arange(len(cats))
            w = 0.11
            for i, v in enumerate(variants):
                if v == "m2" and m2d is not None:
                    dd = m2d[m2d.dataset == ds]
                    vals = [dd[(dd.fault == f) & (dd.severity == s)]
                            ["m2_verdict"].mean() for (f, s), _ in cats]
                else:
                    vals = [d[(d.fault == f) & (d.severity == s) &
                              (d.variant == v)].verdict.mean()
                            for (f, s), _ in cats]
                ax.bar(x + (i - 3) * w, vals, w, label=vlabels[v])
            ax.set_xticks(x, [c[1] for c in cats])
            ax.set_ylim(0, 1.1)
            ax.set_ylabel("Recall")
            ax.set_title(DS_TITLES[ds])
            ax.legend(frameon=False, fontsize=7, ncol=2)
        fig.suptitle("Silent correlation faults: multivariate variant "
                     "sensitivity")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "fig7_mmd_rev.png"))
        plt.close(fig)

    # ------------------------------------------ cluster bootstrap
    cb = os.path.join(RESULTS_DIR, "cluster_bootstrap.csv")
    if os.path.exists(cb):
        md.append("\n## Cluster bootstrap / permutation\n")
        md.append(pd.read_csv(cb).to_markdown(index=False))

    with open(os.path.join(RESULTS_DIR, "results_summary_rev.md"), "w") as f:
        f.write("\n".join(md))
    print("wrote results_summary_rev.md + rev figures + per_fault_table.tex")


if __name__ == "__main__":
    main()
