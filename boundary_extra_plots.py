"""
boundary_extra_plots.py
-----------------------
Extra plots for the boundary-stress study, using the **L2-trained model ONLY**.

For each training size N it loads the L2 checkpoint (.ckpt/scaling/ellipse_<N>.pt),
predicts the fixed 1000-sample test set, and computes two field-level operator
errors of the predicted stress field u = [sxx, syy, sxy] vs the Ansys ground
truth (the u already stored in the test split of Ellipse.nc), each averaged over
the 1000 test cases:

    L2error = mean_s  ||u_pred - u_true||_2 / ||u_true||_2
    H1error = mean_s  sqrt(||u_pred-u_true||^2 + ||grad u_pred - grad u_true||^2)
                      / sqrt(||u_true||^2 + ||grad u_true||^2)

The gradient uses the SAME kNN least-squares operator (k=8) as the H1 training
loss (src/trainer/h1_loss.py). Errors are computed on the DENORMALIZED field in
MPa, so they are physically interpretable stress errors.

The mu/sigma/pdf(KL) errors are read from the existing
.results/boundary_stress/boundary_stress_results.csv (loss == "L2" rows), so no
re-derivation of those.

Outputs (.results/boundary_stress/):
  boundary_extra_results.csv  -- n_train, mu_error, sigma_error, pdf_error_kl,
                                 L2error, H1error  (L2-trained)
  (1) 5 plots vs training size:  mu_error, sigma_error, pdf_error, L2error, H1error
  (2) 6 scatter plots:  {mu,sigma,pdf}_error  vs  {L2error, H1error},
      one point per training size (each point annotated with N).

Run (on the cluster, after the L2 scaling + boundary_stress analysis exist):
    python boundary_extra_plots.py --device cuda:0
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

import boundary_stress_pipeline as bsp
from src.trainer.h1_loss import _knn_grad_operator, _apply_grad

K_NEIGHBORS = 8                 # same as the H1 training loss
EXTRA_CSV = "boundary_extra_results.csv"
EXTRA_FIELDS = ["n_train", "mu_error", "sigma_error", "pdf_error_kl",
                "L2error", "H1error"]


# ------------------------------------------------------------- data loading ---
def load_test_fields(train_nc=bsp.TRAIN_NC, test_size=bsp.TEST_SIZE):
    """Full test coords + Ansys stress field (same slice as the rest of the study)."""
    import xarray as xr
    ds = xr.open_dataset(train_nc)
    x_all = ds["x"].values      # (S, 1, N, 2)
    u_all = ds["u"].values      # (S, 1, N, 3)
    ds.close()
    coords = x_all[-test_size:, 0].astype("float32")   # (S, N, 2)
    u_true = u_all[-test_size:, 0].astype("float32")   # (S, N, 3) MPa
    return coords, u_true


def read_boundary_csv(csv_path):
    """{n_train: {mu_error, sigma_error, pdf_error_kl}} for the L2-trained rows."""
    out = {}
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            if r["loss"] != "L2":
                continue
            out[int(r["n_train"])] = {
                "mu_error": float(r["mu_error"]),
                "sigma_error": float(r["sigma_error"]),
                "pdf_error_kl": float(r["pdf_error_kl"]),
            }
    return out


# ------------------------------------------------------------- field errors ---
def field_errors(pred, true, coords, device, k=K_NEIGHBORS, batch=16):
    """Mean-over-samples relative L2 and relative H1 error of the stress field.

    pred, true: (S, N, 3) MPa.  coords: (S, N, 2).  Returns (L2error, H1error).
    Batched to keep the (B,N,N) kNN distance matrix in memory.
    """
    S = pred.shape[0]
    rel_l2 = np.empty(S, dtype=np.float64)
    rel_h1 = np.empty(S, dtype=np.float64)
    for i in range(0, S, batch):
        sl = slice(i, min(i + batch, S))
        p = torch.as_tensor(pred[sl], dtype=torch.float32, device=device)   # (B,N,3)
        t = torch.as_tensor(true[sl], dtype=torch.float32, device=device)
        c = torch.as_tensor(coords[sl], dtype=torch.float32, device=device)  # (B,N,2)
        with torch.no_grad():
            knn, M = _knn_grad_operator(c, k)
            gp = _apply_grad(p, knn, M)     # (B,N,D,3)
            gt = _apply_grad(t, knn, M)
            val_err = (p - t).pow(2).sum(dim=(1, 2))               # (B,)
            val_den = t.pow(2).sum(dim=(1, 2))
            grad_err = (gp - gt).pow(2).sum(dim=(1, 2, 3))
            grad_den = gt.pow(2).sum(dim=(1, 2, 3))
            l2 = torch.sqrt(val_err) / torch.sqrt(val_den).clamp_min(1e-12)
            h1 = (torch.sqrt(val_err + grad_err)
                  / torch.sqrt(val_den + grad_den).clamp_min(1e-12))
        rel_l2[sl] = l2.cpu().numpy()
        rel_h1[sl] = h1.cpu().numpy()
    return float(rel_l2.mean()), float(rel_h1.mean())


# ------------------------------------------------------------------ plotting ---
def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_vs_size(sizes, values, ylabel, title, path):
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(sizes, values, "o-", color="#1f77b4")
    ax.axhline(0, color="grey", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("Number of training samples")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def plot_scatter(xvals, yvals, sizes, xlabel, ylabel, title, path):
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(7.5, 5))
    order = np.argsort(xvals)
    xs = np.asarray(xvals)[order]; ys = np.asarray(yvals)[order]
    ns = np.asarray(sizes)[order]
    ax.plot(xs, ys, "o-", color="#1f77b4")
    for xv, yv, n in zip(xs, ys, ns):
        ax.annotate(f"N={n}", (xv, yv), textcoords="offset points",
                    xytext=(5, 5), fontsize=8, color="#444")
    ax.axhline(0, color="grey", lw=0.8, ls=":")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, ls=":", alpha=0.5)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


# ------------------------------------------------------------------ main ------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", default=bsp.OUT_DIR)
    ap.add_argument("--knn", type=int, default=K_NEIGHBORS)
    args = ap.parse_args()
    device = args.device
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    boundary_csv = out / bsp.CSV_NAME
    if not boundary_csv.exists():
        raise SystemExit(f"missing {boundary_csv} -- run boundary_stress_pipeline.py first")
    scalar_err = read_boundary_csv(boundary_csv)   # mu/sigma/pdf per size (L2)

    coords, u_true = load_test_fields()
    print(f"test set: {u_true.shape[0]} cases x {u_true.shape[1]} nodes, device={device}")

    rows = []
    for n in bsp.TRAIN_SIZES:
        cp = Path(bsp.CKPT_L2.format(n=n))
        if not cp.exists():
            print(f"[skip] N={n}: no L2 checkpoint ({cp})"); continue
        if n not in scalar_err:
            print(f"[skip] N={n}: no L2 row in {bsp.CSV_NAME} (run boundary_stress first)")
            continue
        trainer = bsp.build_trainer(n, device)
        bsp.load_weights(trainer.model, str(cp), torch.device(device))
        pred = bsp.predict_test(trainer, device)          # (S, N, 3) MPa
        l2e, h1e = field_errors(pred, u_true, coords, device, k=args.knn)
        row = {"n_train": n, **scalar_err[n], "L2error": l2e, "H1error": h1e}
        rows.append(row)
        print(f"  N={n}: L2error={l2e*100:.3f}%  H1error={h1e*100:.3f}%  "
              f"mu_err={row['mu_error']:+.3f}  sd_err={row['sigma_error']:+.3f}  "
              f"KL={row['pdf_error_kl']:.5f}")
        del trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not rows:
        raise SystemExit("no sizes had both an L2 checkpoint and an L2 boundary row")

    # write the extended CSV
    csv_path = out / EXTRA_CSV
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=EXTRA_FIELDS)
        w.writeheader()
        for row in rows:
            w.writerow({k: row[k] for k in EXTRA_FIELDS})
    print(f"\nwrote {csv_path} ({len(rows)} sizes)")

    sizes = [r["n_train"] for r in rows]

    # (1) five metrics vs training size
    vs_specs = [
        ("mu_error",     "mu_error  (GAOT - Ansys)  [MPa]",   "Error in mean von Mises"),
        ("sigma_error",  "sigma_error (GAOT - Ansys) [MPa]",  "Error in std of von Mises"),
        ("pdf_error_kl", "KL( Ansys || GAOT )  [nats]",       "PDF error (KL divergence)"),
        ("L2error",      "relative L2 error  (field)",        "L2 error of stress field"),
        ("H1error",      "relative H1 error  (field)",        "H1 error of stress field"),
    ]
    for key, ylab, ttl in vs_specs:
        plot_vs_size(sizes, [r[key] for r in rows], ylab,
                     f"{ttl} vs training size (L2-trained)",
                     out / f"{key}_vs_size_L2only.png")

    # (2) three scalar errors vs each of L2error / H1error (point per size)
    y_specs = [
        ("mu_error",     "mu_error  [MPa]"),
        ("sigma_error",  "sigma_error  [MPa]"),
        ("pdf_error_kl", "KL( Ansys || GAOT )  [nats]"),
    ]
    x_specs = [("L2error", "relative L2 error (field)"),
               ("H1error", "relative H1 error (field)")]
    for ykey, ylab in y_specs:
        for xkey, xlab in x_specs:
            plot_scatter([r[xkey] for r in rows], [r[ykey] for r in rows], sizes,
                         xlab, ylab, f"{ylab.split('  ')[0]} vs {xlab} (L2-trained)",
                         out / f"{ykey}_vs_{xkey}_L2only.png")

    print(f"saved 5 vs-size plots + 6 scatter plots -> {out}")


if __name__ == "__main__":
    main()
