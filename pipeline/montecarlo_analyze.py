"""
montecarlo_analyze.py -- Monte Carlo analysis stage.

Reads the per-sample relative-L2 errors produced by infer_gaot.py (GAOT vs
Ansys), fits a Normal(mean, std) to that error distribution, runs a normality
check, and plots the error histogram with the fitted Normal overlaid.

This is the headline Monte Carlo result: it turns the uncertainty in the input
geometry (a, b, xh, yh) into the resulting uncertainty in GAOT's accuracy.

Usage:
    python montecarlo_analyze.py --infer-dir pipeline/runs/<name>/infer
    python montecarlo_analyze.py --npz .results/pipeline_infer/predictions.npz
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load_errors(infer_dir, npz, csv_path):
    """Return per-sample relative-L2 error as a FRACTION (not percent)."""
    if npz:
        return np.load(npz)["rel_l2"].astype(float)
    if csv_path is None and infer_dir:
        p = Path(infer_dir) / "predictions.npz"
        if p.exists():
            return np.load(p)["rel_l2"].astype(float)
        csv_path = Path(infer_dir) / "per_sample_error.csv"
    csv_path = Path(csv_path)
    vals = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            vals.append(float(row["rel_l2_percent"]) / 100.0)  # csv is in percent
    return np.asarray(vals, dtype=float)


def normality_check(x):
    """Shapiro-Wilk if scipy is available; else return None."""
    try:
        from scipy import stats
        w, p = stats.shapiro(x)
        return {"test": "shapiro-wilk", "W": float(w), "p_value": float(p)}
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--infer-dir", default=None,
                    help="infer_gaot.py output dir (has predictions.npz / per_sample_error.csv).")
    ap.add_argument("--npz", default=None, help="Directly point at a predictions.npz.")
    ap.add_argument("--csv", default=None, help="Directly point at a per_sample_error.csv.")
    ap.add_argument("--out-dir", default=None,
                    help="Where to write the plot + summary (default: alongside the input).")
    ap.add_argument("--bins", type=int, default=30, help="Histogram bins.")
    args = ap.parse_args()

    err = load_errors(args.infer_dir, args.npz, args.csv)
    err = err[np.isfinite(err)]
    if err.size == 0:
        raise SystemExit("no error values found")
    err_pct = err * 100.0

    mu, sigma = float(np.mean(err_pct)), float(np.std(err_pct, ddof=1))
    summary = {
        "n_samples": int(err.size),
        "rel_l2_percent": {
            "mean": mu,
            "std": sigma,
            "median": float(np.median(err_pct)),
            "min": float(err_pct.min()),
            "max": float(err_pct.max()),
            "p95": float(np.percentile(err_pct, 95)),
        },
        "fitted_normal": {"mean": mu, "std": sigma},
        "normality": normality_check(err_pct),
    }

    out_dir = Path(args.out_dir) if args.out_dir else (
        Path(args.infer_dir) if args.infer_dir else Path(args.npz or args.csv).parent
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "mc_error_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Monte Carlo error distribution over {err.size} samples:")
    print(f"  relative-L2 error  mean={mu:.3f}%  std={sigma:.3f}%  "
          f"median={summary['rel_l2_percent']['median']:.3f}%  "
          f"p95={summary['rel_l2_percent']['p95']:.3f}%  max={err_pct.max():.3f}%")
    print(f"  fitted Normal:  N(mean={mu:.3f}%, std={sigma:.3f}%)")
    if summary["normality"]:
        nm = summary["normality"]
        verdict = "consistent with Normal" if nm["p_value"] > 0.05 else "NOT Normal (reject)"
        print(f"  {nm['test']}: W={nm['W']:.4f}  p={nm['p_value']:.4g}  -> {verdict}")
    else:
        print("  (install scipy for a Shapiro-Wilk normality check)")

    # plot: histogram (density) + fitted Normal overlay
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.hist(err_pct, bins=args.bins, density=True, alpha=0.6,
                color="#4C78A8", edgecolor="white", label="MC samples")
        xs = np.linspace(err_pct.min(), err_pct.max(), 400)
        if sigma > 0:
            pdf = np.exp(-0.5 * ((xs - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
            ax.plot(xs, pdf, color="#E45756", lw=2,
                    label=f"Normal fit\n$\\mu$={mu:.2f}%, $\\sigma$={sigma:.2f}%")
        ax.axvline(mu, color="#E45756", ls="--", lw=1)
        ax.set_xlabel("relative-L2 error (%)  [GAOT vs Ansys]")
        ax.set_ylabel("probability density")
        ax.set_title(f"Monte Carlo error distribution (N={err.size})")
        ax.legend()
        fig.tight_layout()
        png = out_dir / "mc_error_hist.png"
        fig.savefig(png, dpi=150)
        print(f"  saved plot -> {png}")
    except Exception as e:
        print(f"  [warn] plotting skipped ({e!r})")

    print(f"  saved summary -> {out_dir / 'mc_error_summary.json'}")


if __name__ == "__main__":
    main()
