"""
boundary_regression_plots.py
----------------------------
Task 1: how the boundary-stress UQ errors (error in mean, error in std, and the
KL "PDF error") vary with the deterministic field relative-L2 error.

Instead of connecting the per-training-size points with straight segments, we fit
a least-squares regression LINE to each relationship and draw its 95% CONFIDENCE
band (the uncertainty of the fitted mean response, Student-t, n-2 dof).

For the mean and the standard deviation we plot BOTH:
  * absolute error (MPa):  mu_GAOT - mu_Ansys ,  sigma_GAOT - sigma_Ansys
  * relative error (%):    the same divided by the Ansys value
The PDF error is the KL divergence KL(Ansys || GAOT) in nats (already unitless,
so no separate relative form).

x-axis = field relative-L2 error (%) of the L2-trained model.

Data:
  .results/boundary_stress/boundary_extra_results.csv  (n_train, mu_error,
       sigma_error, pdf_error_kl, L2error, H1error)  -- the L2-trained model
  .results/boundary_stress/boundary_stress_results.csv (for mu_ansys, sigma_ansys)

Outputs -> .results/boundary_stress/regression/
  mu_error_abs.png  mu_error_rel.png  sigma_error_abs.png  sigma_error_rel.png
  kl_error.png  and  regression_overview.png
"""

import csv
from pathlib import Path

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BS_DIR = HERE / ".results" / "boundary_stress"
EXTRA = BS_DIR / "boundary_extra_results.csv"
STRESS = BS_DIR / "boundary_stress_results.csv"
OUT = BS_DIR / "regression"


def load_data():
    extra = list(csv.DictReader(open(EXTRA)))
    # Ansys mean/std are constant across sizes (fixed test set); read from L2 rows
    l2 = [r for r in csv.DictReader(open(STRESS)) if r["loss"] == "L2"]
    mu_ansys = float(l2[0]["mu_ansys"])
    sd_ansys = float(l2[0]["sigma_ansys"])
    rows = sorted(extra, key=lambda r: float(r["L2error"]))
    d = {
        "n":        np.array([int(r["n_train"]) for r in rows]),
        "L2pct":    np.array([float(r["L2error"]) * 100.0 for r in rows]),  # %
        "mu_abs":   np.array([float(r["mu_error"]) for r in rows]),          # MPa
        "sd_abs":   np.array([float(r["sigma_error"]) for r in rows]),       # MPa
        "kl":       np.array([float(r["pdf_error_kl"]) for r in rows]),      # nats
    }
    d["mu_rel"] = d["mu_abs"] / mu_ansys * 100.0   # %
    d["sd_rel"] = d["sd_abs"] / sd_ansys * 100.0   # %
    return d, mu_ansys, sd_ansys


def regression_band(x, y, npts=200, level=0.95):
    """Least-squares line y=mx+c and its (1-alpha) confidence band of the mean
    response. Returns (xg, yfit, lo, hi, slope, intercept, r2)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    n = x.size
    m, c = np.polyfit(x, y, 1)
    yhat = m * x + c
    resid = y - yhat
    dof = n - 2
    s = np.sqrt(np.sum(resid**2) / dof)               # residual std error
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
    ax.scatter(x, y, color=color, s=42, zorder=5, edgecolor="white", label="data")
    ax.axhline(0, color="#888888", lw=0.8, ls=":")
    if point_labels is not None:
        for xi, yi, lab in zip(x, y, point_labels):
            ax.annotate(f"N={lab}", (xi, yi), textcoords="offset points",
                        xytext=(5, 5), fontsize=7, color="#444444")
    ax.set_xlabel("field relative-L2 error (%)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d, mu_a, sd_a = load_data()
    C = {"mu": "#1f5fb0", "sd": "#c7772a", "kl": "#2c7d4f"}

    specs = [
        ("mu_abs",  "Error in mean (MPa)",            "Error in mean vs field L2 error", C["mu"], "mu_error_abs.png"),
        ("mu_rel",  "Error in mean (% of Ansys)",     "Relative error in mean vs field L2 error", C["mu"], "mu_error_rel.png"),
        ("sd_abs",  "Error in std. dev. (MPa)",       "Error in std vs field L2 error", C["sd"], "sigma_error_abs.png"),
        ("sd_rel",  "Error in std. dev. (% of Ansys)","Relative error in std vs field L2 error", C["sd"], "sigma_error_rel.png"),
        ("kl",      "KL(Ansys || GAOT)  (nats)",      "PDF error (KL) vs field L2 error", C["kl"], "kl_error.png"),
    ]

    # individual figures
    for key, ylab, ttl, col, fname in specs:
        fig, ax = plt.subplots(figsize=(7.0, 5.0))
        panel(ax, d["L2pct"], d[key], ylab, ttl, col, point_labels=d["n"])
        fig.tight_layout(); fig.savefig(OUT / fname, dpi=180); plt.close(fig)

    # combined overview (2 x 3, last cell hidden)
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    axes = axes.ravel()
    for ax, (key, ylab, ttl, col, _) in zip(axes, specs):
        panel(ax, d["L2pct"], d[key], ylab, ttl, col, point_labels=d["n"])
    axes[-1].axis("off")
    fig.suptitle("Boundary-stress UQ errors vs field relative-L2 error "
                 "(L2-trained model; linear fit + 95% confidence band)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(OUT / "regression_overview.png", dpi=170); plt.close(fig)

    print(f"Ansys reference: mu={mu_a:.3f} MPa  sigma={sd_a:.3f} MPa")
    print(f"points: {d['n'].size}  L2 range {d['L2pct'].min():.2f}-{d['L2pct'].max():.2f}%")
    print(f"saved 5 panels + overview -> {OUT}")


if __name__ == "__main__":
    main()
