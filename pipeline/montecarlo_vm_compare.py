"""
montecarlo_vm_compare.py -- Monte Carlo output analysis: GAOT vs Ansys.

Reads the GAOT prediction and the Ansys ground truth stored by infer_gaot.py
(predictions.npz: u_pred, u_ansys, both [N, nodes, 3] = [sxx, syy, sxy] in MPa),
and for EACH sample computes the peak von Mises stress

    sigma_vm = sqrt(sxx^2 - sxx*syy + syy^2 + 3*sxy^2)      (plane stress)
    peak     = max over the sample's nodes

giving two length-N arrays: peak-von-Mises per case for GAOT and for Ansys.

It then:
  1. Fits an independent Normal(mean, std) to each output distribution.
  2. Plots both histograms with their Normal-fit curves overlaid.
  3. Reports mean and std for each solution, the error in mean and error in std
     (GAOT vs Ansys), and the KL divergence between the two fitted Normals
     (closed form; both directions + symmetric), a single-number measure of how
     different the whole PDFs are.

Usage:
    python montecarlo_vm_compare.py --infer-dir runs/mc1/infer
    python montecarlo_vm_compare.py --npz runs/mc1/infer/predictions.npz
"""

import argparse
import json
from pathlib import Path

import numpy as np


def load_fields(infer_dir, npz):
    """Return (u_pred, u_ansys) each reshaped to (N, nodes, 3), in MPa."""
    p = Path(npz) if npz else Path(infer_dir) / "predictions.npz"
    d = np.load(p)
    up, ua = d["u_pred"], d["u_ansys"]

    def norm(a):
        a = np.asarray(a, dtype=np.float64)
        # accept (N, nodes, 3) or (N, 1, nodes, 3)
        if a.ndim == 4:
            a = a.reshape(a.shape[0], a.shape[2], a.shape[3])
        return a
    return norm(up), norm(ua)


def peak_von_mises(u):
    """u: (N, nodes, 3) -> (N,) peak von Mises stress per sample (plane stress)."""
    sxx, syy, sxy = u[..., 0], u[..., 1], u[..., 2]
    vm = np.sqrt(np.maximum(sxx**2 - sxx * syy + syy**2 + 3.0 * sxy**2, 0.0))
    return vm.max(axis=1)


def fit_normal(x):
    return float(np.mean(x)), float(np.std(x, ddof=1))


def normality(x):
    try:
        from scipy import stats
        w, p = stats.shapiro(x)
        return {"test": "shapiro-wilk", "W": float(w), "p_value": float(p),
                "is_normal_5pct": bool(p > 0.05)}
    except Exception:
        return None


def kl_normal(mu_p, sd_p, mu_q, sd_q):
    """KL( N(mu_p,sd_p) || N(mu_q,sd_q) ), closed form (nats)."""
    sd_p = max(sd_p, 1e-12)
    sd_q = max(sd_q, 1e-12)
    return float(np.log(sd_q / sd_p)
                 + (sd_p**2 + (mu_p - mu_q)**2) / (2.0 * sd_q**2) - 0.5)


def _dist_box_text(dist_path):
    """Build the mu/sigma side-box text from a dist_params.json, or '' if absent."""
    try:
        with open(dist_path) as f:
            params = json.load(f)["params"]
    except Exception:
        return ""
    labels = {"a": "a ", "b": "b ", "x": "xh", "y": "yh"}
    lines = ["input Normals", "(mean, std)"]
    for p in ("a", "b", "x", "y"):
        if p in params:
            lines.append(f"{labels[p]}: {params[p]['mean']:6.2f}, {params[p]['std']:5.2f}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--infer-dir", default=None,
                    help="infer_gaot.py output dir (has predictions.npz).")
    ap.add_argument("--npz", default=None, help="Directly point at a predictions.npz.")
    ap.add_argument("--out-dir", default=None,
                    help="Where to write the plot + summary (default: alongside input).")
    ap.add_argument("--bins", type=int, default=40, help="Histogram bins.")
    ap.add_argument("--title", default=None,
                    help="Scenario label for the plot title.")
    ap.add_argument("--dist-file", default=None,
                    help="dist_params.json (mu/std per a,b,x,y) for the side box; "
                         "default: <infer-dir>/../dist_params.json.")
    ap.add_argument("--l2-error", type=float, default=None,
                    help="base-case field relative-L2 error (%%) to annotate on the side.")
    ap.add_argument("--percentile", default=None,
                    help="L2-error percentile label to annotate on the side.")
    args = ap.parse_args()

    if not args.infer_dir and not args.npz:
        raise SystemExit("give --infer-dir or --npz")

    u_pred, u_ansys = load_fields(args.infer_dir, args.npz)
    vm_gaot = peak_von_mises(u_pred)
    vm_ansys = peak_von_mises(u_ansys)
    n = int(vm_ansys.size)

    mu_g, sd_g = fit_normal(vm_gaot)
    mu_a, sd_a = fit_normal(vm_ansys)

    err_mean = mu_g - mu_a
    err_std = sd_g - sd_a
    kl_ag = kl_normal(mu_a, sd_a, mu_g, sd_g)   # KL(Ansys || GAOT)
    kl_ga = kl_normal(mu_g, sd_g, mu_a, sd_a)   # KL(GAOT || Ansys)

    summary = {
        "n_samples": n,
        "quantity": "peak von Mises stress (MPa) per sample",
        "gaot":  {"mean": mu_g, "std": sd_g, "median": float(np.median(vm_gaot)),
                  "min": float(vm_gaot.min()), "max": float(vm_gaot.max()),
                  "normality": normality(vm_gaot)},
        "ansys": {"mean": mu_a, "std": sd_a, "median": float(np.median(vm_ansys)),
                  "min": float(vm_ansys.min()), "max": float(vm_ansys.max()),
                  "normality": normality(vm_ansys)},
        "error": {
            "mean_abs": err_mean, "mean_pct_of_ansys": float(err_mean / mu_a * 100),
            "std_abs": err_std, "std_pct_of_ansys": float(err_std / sd_a * 100),
        },
        "kl_divergence_nats": {
            "ansys_||_gaot": kl_ag, "gaot_||_ansys": kl_ga,
            "symmetric_avg": 0.5 * (kl_ag + kl_ga),
        },
        "base_case_l2_percent": args.l2_error,
        "l2_percentile": args.percentile,
    }

    out_dir = Path(args.out_dir) if args.out_dir else (
        Path(args.infer_dir) if args.infer_dir else Path(args.npz).parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "vm_compare_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Peak von Mises stress distribution over {n} Monte Carlo samples:")
    print(f"  Ansys :  mean={mu_a:8.3f}  std={sd_a:8.3f}  MPa   "
          f"(median={np.median(vm_ansys):.2f})")
    print(f"  GAOT  :  mean={mu_g:8.3f}  std={sd_g:8.3f}  MPa   "
          f"(median={np.median(vm_gaot):.2f})")
    print(f"  error in mean : {err_mean:+.3f} MPa "
          f"({summary['error']['mean_pct_of_ansys']:+.2f}% of Ansys)")
    print(f"  error in std  : {err_std:+.3f} MPa "
          f"({summary['error']['std_pct_of_ansys']:+.2f}% of Ansys)")
    print(f"  KL(Ansys||GAOT)={kl_ag:.4f}  KL(GAOT||Ansys)={kl_ga:.4f}  "
          f"symmetric={0.5*(kl_ag+kl_ga):.4f} nats")
    for who, arr in (("Ansys", vm_ansys), ("GAOT", vm_gaot)):
        nm = summary["ansys" if who == "Ansys" else "gaot"]["normality"]
        if nm:
            verdict = "~Normal" if nm["is_normal_5pct"] else "NOT Normal"
            print(f"  {who} shapiro-wilk: W={nm['W']:.3f} p={nm['p_value']:.3g} -> {verdict}")

    # ---- plot: both histograms + fitted Normal curves overlaid ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        lo = min(vm_ansys.min(), vm_gaot.min())
        hi = max(vm_ansys.max(), vm_gaot.max())
        bins = np.linspace(lo, hi, args.bins + 1)
        xs = np.linspace(lo, hi, 400)

        def npdf(x, mu, sd):
            sd = max(sd, 1e-12)
            return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))

        fig, ax = plt.subplots(figsize=(8.5, 5))
        ax.hist(vm_ansys, bins=bins, density=True, alpha=0.45, color="#4C78A8",
                edgecolor="white", label=f"Ansys (μ={mu_a:.0f}, σ={sd_a:.0f})")
        ax.hist(vm_gaot, bins=bins, density=True, alpha=0.45, color="#E45756",
                edgecolor="white", label=f"GAOT (μ={mu_g:.0f}, σ={sd_g:.0f})")
        ax.plot(xs, npdf(xs, mu_a, sd_a), color="#1B3A6B", lw=2, label="Ansys Normal fit")
        ax.plot(xs, npdf(xs, mu_g, sd_g), color="#8B2B2A", lw=2, label="GAOT Normal fit")
        ax.axvline(mu_a, color="#1B3A6B", ls="--", lw=1)
        ax.axvline(mu_g, color="#8B2B2A", ls="--", lw=1)
        ax.set_xlabel("peak von Mises stress (MPa)")
        ax.set_ylabel("probability density")
        head = args.title if args.title else "Monte Carlo peak von Mises: GAOT vs Ansys"
        ax.set_title(f"{head}\nN={n}   KL(Ansys||GAOT)={kl_ag:.3f} nats   "
                     f"Δμ={err_mean:+.2f}  Δσ={err_std:+.2f} MPa", fontsize=10)
        ax.legend(fontsize=9, loc="upper right")

        # input-distribution side box: mu, sigma for a, b, xh, yh
        dist_path = Path(args.dist_file) if args.dist_file else (
            out_dir.parent / "dist_params.json")
        box = _dist_box_text(dist_path)
        # annotate the base-case L2 error / percentile on the side
        extra = []
        if args.percentile is not None:
            extra.append(f"L2 percentile: {args.percentile}")
        if args.l2_error is not None:
            extra.append(f"base L2 error: {args.l2_error:.3f}%")
        if extra:
            box = (box + "\n\n" + "\n".join(extra)) if box else "\n".join(extra)
        if box:
            ax.text(1.02, 0.5, box, transform=ax.transAxes, va="center", ha="left",
                    fontsize=8.5, family="monospace",
                    bbox=dict(boxstyle="round", fc="#f5f5f5", ec="#888"))
            fig.subplots_adjust(right=0.74)
        else:
            fig.tight_layout()
        png = out_dir / "vm_compare_hist.png"
        fig.savefig(png, dpi=150, bbox_inches="tight")
        print(f"  saved plot -> {png}")
    except Exception as e:
        print(f"  [warn] plotting skipped ({e!r})")

    print(f"  saved summary -> {out_dir / 'vm_compare_summary.json'}")


if __name__ == "__main__":
    main()
