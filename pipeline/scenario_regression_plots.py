"""
scenario_regression_plots.py
----------------------------
Regression of the peak-von-Mises UQ errors (error in mean, error in std, and the
PDF difference) against the field relative-L2 error, over the 20 HAND-PICKED
Monte Carlo scenarios in mc_scenarios.py (the random/extreme cases plus the best
and the worst case).

Each scenario's x-value (L2 error) is its MEAN per-sample field relative-L2 error
over the 1000 Monte Carlo samples, computed from
    runs/scnNN/infer/predictions.npz   (u_pred, u_ansys, MPa)
using the same relative-L2 definition as the rest of the study:
    ||u_pred - u_ansys|| / ||u_ansys||   per sample, then averaged over the scenario.

Each scenario's y-values come from
    runs/scnNN/infer/vm_compare_summary.json
    mu error : abs (MPa) + rel (% of Ansys)
    sd error : abs (MPa) + rel (% of Ansys)
    PDF error: KL(Ansys||GAOT) [nats]  and  Hellinger distance [0..1]

APPROPRIATE SCALE: the worst case sits at a very high L2 while the other 19 cluster
at low L2, so on a linear x-axis everything but the worst point is crushed together.
We therefore fit each relationship against log10(L2) and draw it on a LOG x-axis,
which spreads the clustered scenarios out and keeps the lone worst case from
dominating both the view and the fit. The fitted line is
    y = m * log10(L2%) + c
with its 95% confidence band (Student-t, n-2 dof).

Outputs -> <out-dir> (default runs/mc_summary/regression/):
  scenario_l2_errors.csv
  mu_error_abs.png  mu_error_rel.png  sigma_error_abs.png  sigma_error_rel.png
  pdf_error_kl.png  pdf_error_hellinger.png  regression_overview.png

Run on a compute node (needs the predictions.npz); it is light (numpy+matplotlib):
    python scenario_regression_plots.py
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

import mc_scenarios as S

HERE = Path(__file__).resolve().parent


def mean_rel_l2_percent(npz_path):
    """Mean per-sample field relative-L2 error (%) over a scenario's samples."""
    d = np.load(npz_path)
    up, ua = d["u_pred"], d["u_ansys"]

    def norm(a):
        a = np.asarray(a, np.float64)
        if a.ndim == 4:                 # (N,1,nodes,3) -> (N,nodes,3)
            a = a.reshape(a.shape[0], a.shape[2], a.shape[3])
        return a
    up, ua = norm(up), norm(ua)
    diff = (up - ua).reshape(up.shape[0], -1)
    den = ua.reshape(ua.shape[0], -1)
    rl2 = np.linalg.norm(diff, axis=1) / (np.linalg.norm(den, axis=1) + 1e-12)
    return float(rl2.mean() * 100.0)


def hellinger_normal(mu_p, sd_p, mu_q, sd_q):
    sd_p = max(sd_p, 1e-12); sd_q = max(sd_q, 1e-12)
    coef = np.sqrt(2.0 * sd_p * sd_q / (sd_p**2 + sd_q**2))
    expo = np.exp(-0.25 * (mu_p - mu_q)**2 / (sd_p**2 + sd_q**2))
    return float(np.sqrt(max(1.0 - coef * expo, 0.0)))


def load_points(runs_dir):
    recs = []
    for i, sc in enumerate(S.SCENARIOS, 1):
        base = runs_dir / f"scn{i:02d}" / "infer"
        sj = base / "vm_compare_summary.json"
        npz = base / "predictions.npz"
        if not sj.exists() or not npz.exists():
            print(f"  [skip] scenario {i}: missing summary or predictions")
            continue
        s = json.load(open(sj))
        l2 = mean_rel_l2_percent(npz)
        err = s["error"]
        recs.append({
            "scenario": i, "label": sc[0], "L2pct": l2,
            "mu_abs": float(err["mean_abs"]), "mu_rel": float(err["mean_pct_of_ansys"]),
            "sd_abs": float(err["std_abs"]),  "sd_rel": float(err["std_pct_of_ansys"]),
            "kl": float(s["kl_divergence_nats"]["ansys_||_gaot"]),
            "hd": hellinger_normal(s["ansys"]["mean"], s["ansys"]["std"],
                                   s["gaot"]["mean"], s["gaot"]["std"]),
        })
    if len(recs) < 3:
        raise SystemExit(f"only {len(recs)} scenarios found; need >=3.")
    recs.sort(key=lambda r: r["L2pct"])
    return recs


def regression_band_log(x, y, npts=200, level=0.95):
    """Least-squares line  y = m*log10(x) + c  with its (1-alpha) confidence band.
    Returns (xg, yfit, lo, hi, slope, intercept, r2); xg is in original x units."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    t = np.log10(x)
    n = t.size
    m, c = np.polyfit(t, y, 1)
    yhat = m * t + c
    resid = y - yhat
    dof = n - 2
    s = np.sqrt(np.sum(resid**2) / dof)
    tbar = t.mean()
    Stt = np.sum((t - tbar)**2)
    ss_tot = np.sum((y - y.mean())**2)
    r2 = 1.0 - np.sum(resid**2) / ss_tot if ss_tot > 0 else 0.0
    tcrit = stats.t.ppf(0.5 + level / 2.0, dof)
    tg = np.linspace(t.min(), t.max(), npts)
    yg = m * tg + c
    se = s * np.sqrt(1.0 / n + (tg - tbar)**2 / Stt)
    half = tcrit * se
    return 10.0**tg, yg, yg - half, yg + half, m, c, r2


def panel(ax, x, y, labels, ylabel, title, color):
    xg, yg, lo, hi, m, c, r2 = regression_band_log(x, y)
    ax.fill_between(xg, lo, hi, color=color, alpha=0.18, lw=0,
                    label="95% confidence band")
    ax.plot(xg, yg, color=color, lw=2,
            label=f"fit: y = {m:.3g}·log₁₀(L2) + {c:.3g}  (R²={r2:.2f})")
    ax.scatter(x, y, color=color, s=46, zorder=5, edgecolor="white", label="scenarios")
    ax.axhline(0, color="#888888", lw=0.8, ls=":")
    for xi, yi, lab in zip(x, y, labels):
        ax.annotate(str(lab), (xi, yi), textcoords="offset points",
                    xytext=(4, 4), fontsize=7, color="#444444")
    ax.set_xscale("log")
    ax.set_xlabel("mean field relative-L2 error (%)  [log scale]")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="best")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default=str(HERE / "runs"),
                    help="folder holding scnNN/infer/ (default: ./runs).")
    ap.add_argument("--out-dir", default=str(HERE / "runs" / "mc_summary" / "regression"))
    args = ap.parse_args()

    runs_dir = Path(args.runs_dir)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    recs = load_points(runs_dir)

    # CSV of the numbers behind the plots
    fields = ["scenario", "label", "L2pct", "mu_abs", "mu_rel",
              "sd_abs", "sd_rel", "kl", "hd"]
    with open(out / "scenario_l2_errors.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in recs:
            w.writerow({k: (round(r[k], 5) if isinstance(r[k], float) else r[k])
                        for k in fields})

    x = np.array([r["L2pct"] for r in recs])
    lab = [r["scenario"] for r in recs]
    g = lambda k: np.array([r[k] for r in recs])
    C = {"mu": "#1f5fb0", "sd": "#c7772a", "kl": "#2c7d4f", "hd": "#7a4fa0"}

    specs = [
        ("mu_abs", "Error in mean (MPa)",             "Error in mean vs L2 error",            C["mu"], "mu_error_abs.png"),
        ("mu_rel", "Error in mean (% of Ansys)",      "Relative error in mean vs L2 error",   C["mu"], "mu_error_rel.png"),
        ("sd_abs", "Error in std. dev. (MPa)",        "Error in std vs L2 error",             C["sd"], "sigma_error_abs.png"),
        ("sd_rel", "Error in std. dev. (% of Ansys)", "Relative error in std vs L2 error",    C["sd"], "sigma_error_rel.png"),
        ("kl",     "KL(Ansys || GAOT)  (nats)",       "PDF error (KL divergence) vs L2 error", C["kl"], "pdf_error_kl.png"),
        ("hd",     "Hellinger distance  (0–1)",  "PDF error (Hellinger) vs L2 error",    C["hd"], "pdf_error_hellinger.png"),
    ]
    for key, ylab, ttl, col, fname in specs:
        fig, ax = plt.subplots(figsize=(7.2, 5.0))
        panel(ax, x, g(key), lab, ylab, ttl, col)
        fig.tight_layout(); fig.savefig(out / fname, dpi=180); plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for ax, (key, ylab, ttl, col, _) in zip(axes.ravel(), specs):
        panel(ax, x, g(key), lab, ylab, ttl, col)
    fig.suptitle("Peak von Mises UQ errors vs field relative-L2 error "
                 "(20 scenarios; log-L2 axis; linear fit in log10(L2) + 95% band)",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out / "regression_overview.png", dpi=170); plt.close(fig)

    print(f"scenarios used: {len(recs)}")
    print(f"L2 range: {x.min():.3f}%  ..  {x.max():.3f}%  "
          f"(worst = scenario {lab[int(np.argmax(x))]})")
    print(f"saved CSV + 6 panels + overview -> {out}")


if __name__ == "__main__":
    main()
