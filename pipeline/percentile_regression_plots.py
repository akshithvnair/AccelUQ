"""
percentile_regression_plots.py
------------------------------
How the peak-von-Mises UQ errors (error in mean, error in std, and the PDF
difference) vary with the deterministic field relative-L2 error, using the 10
PERCENTILE Monte Carlo runs produced by run_mc_percentiles.py.

Each percentile run gives one data point:
  x = base-case field relative-L2 error (%)          (percentile_cases.csv / summary)
  y = { mu error (abs MPa, rel %),
        sigma error (abs MPa, rel %),
        PDF error: KL(Ansys||GAOT) [nats]  and  Hellinger distance [0..1] }
read from runs/pctNNN/infer/vm_compare_summary.json.

For each relationship we fit a least-squares regression LINE and draw its 95%
CONFIDENCE band (uncertainty of the fitted mean response, Student-t, n-2 dof)
instead of connecting the points.

PDF error in two forms (the "absolute" and "relative" companions):
  * KL(Ansys || GAOT) in nats           -- unbounded divergence
  * Hellinger distance H in [0, 1]      -- bounded, scale-free, closed form for
                                           two Normals (a natural "relative" PDF gap)

Outputs -> .results/percentile_regression/
  mu_error_abs.png  mu_error_rel.png  sigma_error_abs.png  sigma_error_rel.png
  pdf_error_kl.png  pdf_error_hellinger.png  and  regression_overview.png

Run (pure matplotlib, no GPU/Ansys) from the pipeline dir:
    python percentile_regression_plots.py
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
# Default data root is the script dir, but --data-dir can point at an extracted
# mc_percentiles_results folder (which holds percentile_cases.csv and runs/).
DEFAULT_DATA = HERE
DEFAULT_OUT = HERE / ".results" / "percentile_regression"


def hellinger_normal(mu_p, sd_p, mu_q, sd_q):
    """Hellinger distance between N(mu_p,sd_p) and N(mu_q,sd_q), in [0,1]."""
    sd_p = max(sd_p, 1e-12); sd_q = max(sd_q, 1e-12)
    coef = np.sqrt(2.0 * sd_p * sd_q / (sd_p**2 + sd_q**2))
    expo = np.exp(-0.25 * (mu_p - mu_q)**2 / (sd_p**2 + sd_q**2))
    h2 = 1.0 - coef * expo
    return float(np.sqrt(max(h2, 0.0)))


def load_points(data_dir):
    """Return a dict of arrays, one entry per percentile run, sorted by L2."""
    cases_csv = data_dir / "percentile_cases.csv"
    runs = data_dir / "runs"
    if not cases_csv.exists():
        raise SystemExit(f"missing {cases_csv}; point --data-dir at the "
                         f"extracted mc_percentiles_results folder.")
    cases = list(csv.DictReader(open(cases_csv)))
    recs = []
    for c in cases:
        p = int(c["percentile"])
        sj = runs / f"pct{p:03d}" / "infer" / "vm_compare_summary.json"
        if not sj.exists():
            print(f"  [skip] percentile {p}: missing {sj}")
            continue
        s = json.load(open(sj))
        # x: prefer the summary's base-case L2, fall back to the CSV
        l2 = s.get("base_case_l2_percent")
        if l2 is None:
            l2 = float(c["rel_l2_percent"])
        err = s["error"]
        kl = s["kl_divergence_nats"]["ansys_||_gaot"]
        hd = hellinger_normal(s["ansys"]["mean"], s["ansys"]["std"],
                              s["gaot"]["mean"], s["gaot"]["std"])
        recs.append({
            "p": p, "L2pct": float(l2),
            "mu_abs": float(err["mean_abs"]), "mu_rel": float(err["mean_pct_of_ansys"]),
            "sd_abs": float(err["std_abs"]),  "sd_rel": float(err["std_pct_of_ansys"]),
            "kl": float(kl), "hd": hd,
        })
    if len(recs) < 3:
        raise SystemExit(f"only {len(recs)} percentile summaries found; need >=3 to fit.")
    recs.sort(key=lambda r: r["L2pct"])
    keys = ["p", "L2pct", "mu_abs", "mu_rel", "sd_abs", "sd_rel", "kl", "hd"]
    return {k: np.array([r[k] for r in recs], float) for k in keys}


def regression_band(x, y, npts=200, level=0.95):
    """Least-squares line y=mx+c + (1-alpha) confidence band of the mean response.
    Returns (xg, yfit, lo, hi, slope, intercept, r2)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    n = x.size
    m, c = np.polyfit(x, y, 1)
    yhat = m * x + c
    resid = y - yhat
    dof = n - 2
    s = np.sqrt(np.sum(resid**2) / dof)
    xbar = x.mean()
    Sxx = np.sum((x - xbar)**2)
    ss_tot = np.sum((y - y.mean())**2)
    r2 = 1.0 - np.sum(resid**2) / ss_tot if ss_tot > 0 else 0.0
    tcrit = stats.t.ppf(0.5 + level / 2.0, dof)
    xg = np.linspace(x.min(), x.max(), npts)
    yg = m * xg + c
    se_mean = s * np.sqrt(1.0 / n + (xg - xbar)**2 / Sxx)
    half = tcrit * se_mean
    return xg, yg, yg - half, yg + half, m, c, r2


def panel(ax, x, y, ylabel, title, color, point_labels=None):
    xg, yg, lo, hi, m, c, r2 = regression_band(x, y)
    ax.fill_between(xg, lo, hi, color=color, alpha=0.18, lw=0,
                    label="95% confidence band")
    ax.plot(xg, yg, color=color, lw=2,
            label=f"fit: y = {m:.3g}x + {c:.3g}   (R²={r2:.2f})")
    ax.scatter(x, y, color=color, s=46, zorder=5, edgecolor="white", label="percentile runs")
    ax.axhline(0, color="#888888", lw=0.8, ls=":")
    if point_labels is not None:
        for xi, yi, lab in zip(x, y, point_labels):
            ax.annotate(f"p{int(lab)}", (xi, yi), textcoords="offset points",
                        xytext=(5, 5), fontsize=7, color="#444444")
    ax.set_xlabel("base-case field relative-L2 error (%)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA),
                    help="folder holding percentile_cases.csv and runs/ "
                         "(e.g. the extracted mc_percentiles_results).")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT),
                    help="where to write the plots.")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    OUT = Path(args.out_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    d = load_points(data_dir)
    C = {"mu": "#1f5fb0", "sd": "#c7772a", "kl": "#2c7d4f", "hd": "#7a4fa0"}

    specs = [
        ("mu_abs", "Error in mean (MPa)",              "Error in mean vs L2 error",            C["mu"], "mu_error_abs.png"),
        ("mu_rel", "Error in mean (% of Ansys)",       "Relative error in mean vs L2 error",   C["mu"], "mu_error_rel.png"),
        ("sd_abs", "Error in std. dev. (MPa)",         "Error in std vs L2 error",             C["sd"], "sigma_error_abs.png"),
        ("sd_rel", "Error in std. dev. (% of Ansys)",  "Relative error in std vs L2 error",    C["sd"], "sigma_error_rel.png"),
        ("kl",     "KL(Ansys || GAOT)  (nats)",        "PDF error (KL divergence) vs L2 error", C["kl"], "pdf_error_kl.png"),
        ("hd",     "Hellinger distance  (0–1)",   "PDF error (Hellinger) vs L2 error",    C["hd"], "pdf_error_hellinger.png"),
    ]

    for key, ylab, ttl, col, fname in specs:
        fig, ax = plt.subplots(figsize=(7.0, 5.0))
        panel(ax, d["L2pct"], d[key], ylab, ttl, col, point_labels=d["p"])
        fig.tight_layout(); fig.savefig(OUT / fname, dpi=180); plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for ax, (key, ylab, ttl, col, _) in zip(axes.ravel(), specs):
        panel(ax, d["L2pct"], d[key], ylab, ttl, col, point_labels=d["p"])
    fig.suptitle("Peak von Mises UQ errors vs base-case field relative-L2 error "
                 "(10 percentile Monte Carlo runs; linear fit + 95% confidence band)",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(OUT / "regression_overview.png", dpi=170); plt.close(fig)

    print(f"points: {d['p'].size}  percentiles={[int(p) for p in d['p']]}")
    print(f"L2 range: {d['L2pct'].min():.3f}%  ..  {d['L2pct'].max():.3f}%")
    print(f"saved 6 panels + overview -> {OUT}")


if __name__ == "__main__":
    main()
