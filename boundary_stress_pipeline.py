"""
boundary_stress_pipeline.py
---------------------------
For each training-set size N and each loss type (L2 and H1), load the trained
GAOT model, predict the stress field on the fixed 1000-sample test set, and at the
LEFTMOST point of each sample's hole boundary (the hole-edge node with the
smallest x) read the von Mises stress for both GAOT and Ansys. Over the 1000 test
cases this gives two distributions of peak-location stress; we compare them:

    mu_error    = mu_GAOT    - mu_Ansys
    sigma_error = sigma_GAOT - sigma_Ansys
    pdf_error   = KL( N(mu_Ansys, sigma_Ansys) || N(mu_GAOT, sigma_GAOT) )   (nats)

repeated across all training sizes, for the L2-trained and the H1-trained models.

This module is used two ways:
  * STANDALONE (python boundary_stress_pipeline.py): builds a test-only trainer per
    size, loads the L2 and H1 checkpoints, and produces the CSV + plots for every
    size whose checkpoint currently exists (missing ones are skipped).
  * INCREMENTALLY from h1_scaling.py: right after a size finishes H1 training, that
    script calls analyze_model()/append_result_row()/make_plots() with the model
    already in memory, so the CSV + plots fill in size-by-size.

Checkpoints:  L2 .ckpt/scaling/ellipse_<N>.pt   H1 .ckpt/scaling_h1/ellipse_<N>.pt
Outputs (.results/boundary_stress/): boundary_stress_results.csv and, per metric,
  mu_error / sigma_error / pdferror  vs size, one plot each for L2 and H1
  (+ *_combined.png overlays).
"""

import os
import csv
import argparse
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from omegaconf import OmegaConf

from src.trainer.stat import StaticTrainer_VX, move_to_device

TRAIN_SIZES = [100, 250, 500, 1000, 2000, 4000, 5000, 5997]
TEST_SIZE = 1000
BASE_CONFIG = "config/examples/time_indep/ellipse.json"
TRAIN_NC = ".results/Ellipse.nc"
CKPT_L2 = ".ckpt/scaling/ellipse_{n}.pt"
CKPT_H1 = ".ckpt/scaling_h1/ellipse_{n}.pt"
OUT_DIR = ".results/boundary_stress"
CSV_NAME = "boundary_stress_results.csv"
BOUNDARY_TOL = 2e-3   # |signed distance| below this = on the hole boundary
CSV_FIELDS = ["n_train", "loss", "mu_gaot", "sigma_gaot", "mu_ansys", "sigma_ansys",
              "mu_error", "sigma_error", "pdf_error_kl"]


# ---------------------------------------------------------------- utilities --
def von_mises(u):
    """u: (..., 3) = [sxx, syy, sxy] -> (...,) von Mises (plane stress)."""
    sxx, syy, sxy = u[..., 0], u[..., 1], u[..., 2]
    return np.sqrt(np.maximum(sxx**2 - sxx * syy + syy**2 + 3.0 * sxy**2, 0.0))


def leftmost_boundary_indices(coords, c):
    """coords: (S, N, 2), c: (S, N) signed distance. Return (S,) node index of the
    hole-edge node (|c|<tol) with the smallest x, per sample."""
    S = coords.shape[0]
    idx = np.empty(S, dtype=np.int64)
    x = coords[..., 0]
    for s in range(S):
        mask = np.abs(c[s]) < BOUNDARY_TOL
        if not mask.any():
            mask = c[s] <= c[s].min() + BOUNDARY_TOL
        idx[s] = int(np.argmin(np.where(mask, x[s], np.inf)))
    return idx


def kl_normal(mu_p, sd_p, mu_q, sd_q):
    """KL( N(mu_p,sd_p) || N(mu_q,sd_q) ), closed form (nats)."""
    sd_p = max(sd_p, 1e-12); sd_q = max(sd_q, 1e-12)
    return float(np.log(sd_q / sd_p)
                 + (sd_p**2 + (mu_p - mu_q)**2) / (2.0 * sd_q**2) - 0.5)


def load_weights(model, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    model.load_state_dict(state, strict=False)


# ------------------------------------------------------- test-set context ----
def load_test_context(train_nc=TRAIN_NC, test_size=TEST_SIZE):
    """Load the fixed test geometry + Ansys ground truth once. Returns a dict with
    the per-sample leftmost-boundary node index and the Ansys von Mises stats."""
    ds = xr.open_dataset(train_nc)
    x_all = ds["x"].values; c_all = ds["c"].values; u_all = ds["u"].values
    ds.close()
    coords_test = x_all[-test_size:, 0]          # (S, N, 2)
    c_test = c_all[-test_size:, 0, :, 0]         # (S, N)
    u_ansys = u_all[-test_size:, 0]              # (S, N, 3), MPa
    left_idx = leftmost_boundary_indices(coords_test, c_test)
    rows = np.arange(test_size)
    vm_ansys = von_mises(u_ansys[rows, left_idx])
    return {
        "rows": rows, "left_idx": left_idx, "vm_ansys": vm_ansys,
        "mu_ansys": float(vm_ansys.mean()), "sigma_ansys": float(vm_ansys.std(ddof=1)),
    }


def errors_from_pred(pred, ctx):
    """pred: (S, N, 3) MPa. Return a result dict (mu/sigma/errors/KL) for one model."""
    vm_gaot = von_mises(pred[ctx["rows"], ctx["left_idx"]])
    mu_g, sd_g = float(vm_gaot.mean()), float(vm_gaot.std(ddof=1))
    mu_a, sd_a = ctx["mu_ansys"], ctx["sigma_ansys"]
    return {
        "mu_gaot": mu_g, "sigma_gaot": sd_g, "mu_ansys": mu_a, "sigma_ansys": sd_a,
        "mu_error": mu_g - mu_a, "sigma_error": sd_g - sd_a,
        "pdf_error_kl": kl_normal(mu_a, sd_a, mu_g, sd_g),   # KL(Ansys || GAOT)
    }


# ------------------------------------------------------------------ CSV I/O --
def done_pairs(csv_path):
    """Set of (n_train, loss) already in the CSV, to avoid duplicate rows."""
    done = set()
    if Path(csv_path).exists():
        with open(csv_path) as f:
            for r in csv.DictReader(f):
                done.add((int(r["n_train"]), r["loss"]))
    return done


def append_result_row(csv_path, row):
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    new = not Path(csv_path).exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row[k] for k in CSV_FIELDS})


# ---------------------------------------------------------------- plotting ---
def _plot(sizes, values, ylabel, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(sizes, values, "o-", color="#1f77b4")
    ax.axhline(0, color="grey", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("Number of training samples"); ax.set_ylabel(ylabel)
    ax.set_title(title); ax.grid(True, which="both", ls=":", alpha=0.5)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def _plot_combined(sl, vl, sh, vh, ylabel, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 5))
    if sl:
        ax.plot(sl, vl, "o-", color="#1f77b4", label="L2-trained")
    if sh:
        ax.plot(sh, vh, "s--", color="#d62728", label="H1-trained")
    ax.axhline(0, color="grey", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("Number of training samples"); ax.set_ylabel(ylabel)
    ax.set_title(title); ax.grid(True, which="both", ls=":", alpha=0.5); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def make_plots(csv_path, out_dir=OUT_DIR):
    """(Re)generate the 6 plots + 3 combined overlays from the current CSV."""
    out = Path(out_dir)
    rows = []
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            rows.append(r)

    def series(loss, key):
        rs = sorted((r for r in rows if r["loss"] == loss), key=lambda r: int(r["n_train"]))
        return [int(r["n_train"]) for r in rs], [float(r[key]) for r in rs]

    specs = [
        ("mu_error",    "mu_error",     "mu_error  (GAOT - Ansys)  [MPa]",  "Error in mean von Mises"),
        ("sigma_error", "sigma_error",  "sigma_error (GAOT - Ansys) [MPa]", "Error in std of von Mises"),
        ("pdferror",    "pdf_error_kl", "KL( Ansys || GAOT )  [nats]",      "PDF error (KL divergence)"),
    ]
    for fname, key, ylab, ttl in specs:
        for loss in ("L2", "H1"):
            s, v = series(loss, key)
            if s:
                _plot(s, v, ylab, f"{ttl} vs training size ({loss}-trained)",
                      out / f"{fname}_vs_size_{loss}.png")
        sl, vl = series("L2", key); sh, vh = series("H1", key)
        _plot_combined(sl, vl, sh, vh, ylab, f"{ttl} vs training size",
                       out / f"{fname}_combined.png")


# ------------------------------------------------------------------ trainer --
def build_trainer(n, device):
    """Test-only StaticTrainer_VX whose normalization matches a model trained on
    the first n samples (train=False skips train-graph building)."""
    cfg = OmegaConf.to_container(OmegaConf.load(BASE_CONFIG), resolve=True)
    cfg["setup"]["train"] = False
    cfg["setup"]["test"] = True
    cfg["setup"]["ckpt"] = False
    cfg["setup"]["distributed"] = False
    cfg["setup"]["device"] = device
    cfg["dataset"]["train_size"] = n
    cfg["dataset"]["val_size"] = 0
    cfg["dataset"]["test_size"] = TEST_SIZE
    cfg["dataset"]["num_workers"] = 0
    arg = argparse.Namespace(**cfg)
    arg.datarow = {}
    return StaticTrainer_VX(arg)


def predict_test(trainer, device):
    """Return denormalized predictions (S, N, 3) in MPa, in test order."""
    model = trainer.model.to(device); model.eval()
    ltc = trainer.latent_tokens_coord.to(device)
    u_std = trainer.u_std.to(device); u_mean = trainer.u_mean.to(device)
    preds = []
    with torch.no_grad():
        for x_b, y_b, coord_b, eg, dg in trainer.test_loader:
            x_b, coord_b = x_b.to(device), coord_b.to(device)
            if eg[0] is not None:
                eg = move_to_device(eg, device); dg = move_to_device(dg, device)
                pred = model(latent_tokens_coord=ltc, xcoord=coord_b, pndata=x_b,
                             encoder_nbrs=eg, decoder_nbrs=dg)
            else:
                pred = model(latent_tokens_coord=ltc, xcoord=coord_b, pndata=x_b,
                             encoder_nbrs=None, decoder_nbrs=None)
            pdn = pred * u_std + u_mean
            if pdn.dim() == 4:
                pdn = pdn[:, 0]
            preds.append(pdn.cpu().numpy())
    return np.concatenate(preds, axis=0)


# --------------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", default=OUT_DIR)
    args = ap.parse_args()
    device = args.device
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    csv_path = out / CSV_NAME

    ctx = load_test_context()
    print(f"Ansys leftmost-point von Mises: mean={ctx['mu_ansys']:.3f} "
          f"std={ctx['sigma_ansys']:.3f} MPa")
    done = done_pairs(csv_path)

    for n in TRAIN_SIZES:
        have = {"L2": Path(CKPT_L2.format(n=n)).exists(),
                "H1": Path(CKPT_H1.format(n=n)).exists()}
        if not any(have.values()):
            print(f"[skip] N={n}: no checkpoints."); continue
        trainer = build_trainer(n, device)  # normalization shared by L2 & H1 at this N
        for loss_name, tmpl in (("L2", CKPT_L2), ("H1", CKPT_H1)):
            if (n, loss_name) in done:
                print(f"  N={n} {loss_name}: already in CSV, skipped"); continue
            cp = Path(tmpl.format(n=n))
            if not cp.exists():
                print(f"  N={n} {loss_name}: checkpoint missing, skipped"); continue
            load_weights(trainer.model, str(cp), torch.device(device))
            res = errors_from_pred(predict_test(trainer, device), ctx)
            row = {"n_train": n, "loss": loss_name, **res}
            append_result_row(csv_path, row)
            print(f"  N={n} {loss_name}: mu_err={res['mu_error']:+.3f} "
                  f"sd_err={res['sigma_error']:+.3f} KL={res['pdf_error_kl']:.5f}")
        del trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    make_plots(csv_path, out)
    print(f"\nsaved {csv_path} and plots -> {out}")


if __name__ == "__main__":
    main()
