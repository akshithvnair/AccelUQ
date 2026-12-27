"""
h1_scaling.py
-------------
Learning-curve training on the Ellipse dataset, but with the H1 (gradient-aware)
loss instead of plain MSE/L2. This is the H1 counterpart of scaling_study.py.

For each training-set size N in TRAIN_SIZES it trains goat2d_vx with the H1 loss
    L = MSE(u) + MSE(grad u)
on the FIRST N cases (val/test fixed at 1000 each) for the full epoch budget, and
saves the best model to .ckpt/scaling_h1/ellipse_<N>.pt. Those checkpoints are
consumed later by boundary_stress_pipeline.py.

Resumable (for the auto-chained SLURM job): sizes whose checkpoint already exists
are skipped, and an interrupted size resumes from its own .resume checkpoint.

Run:  python -u h1_scaling.py
"""

import os
import csv
import time
import argparse

import torch
from omegaconf import OmegaConf

from src.trainer.stat_h1 import StaticTrainer_VX_H1
from src.trainer.utils.cal_metric import compute_batch_errors, compute_final_metric
from src.trainer.stat import move_to_device
import boundary_stress_pipeline as bsp

EPSILON = 1e-10

# --- study configuration ---------------------------------------------------
BASE_CONFIG = "config/examples/time_indep/ellipse.json"
TRAIN_SIZES = [100, 250, 500, 1000, 2000, 4000, 5000, 5997]
VAL_SIZE = 1000
TEST_SIZE = 1000
H1_K = 8               # neighbours for the kNN gradient estimate
H1_GRAD_WEIGHT = 1.0   # weight on the gradient term (H1 = MSE(u) + w*MSE(grad u))
H1_BATCH_SIZE = 64     # match the L2 study (fair comparison + good GPU utilisation);
#                        the kNN gradient adds ~2 GB, which fits on the sgpu GPUs

RESULTS_DIR = ".results/scaling_h1"
RESULTS_CSV = os.path.join(RESULTS_DIR, "scaling_h1_results.csv")
DONE_MARKER = os.path.join(RESULTS_DIR, "ALL_DONE")

# incremental boundary-stress analysis (so mu/sigma/KL errors for L2 & H1 are
# computed + stored right after each size finishes, not only at the very end)
BSTRESS_DIR = ".results/boundary_stress"
BSTRESS_CSV = os.path.join(BSTRESS_DIR, bsp.CSV_NAME)
_BCTX = None  # cached test-set context


def analyze_size(n, trainer):
    """Right after size N finishes H1 training: compute the leftmost-point von
    Mises mu/sigma/KL errors for BOTH the just-trained H1 model (in memory) and
    the existing L2 checkpoint (same normalization at this N), append to the
    boundary-stress CSV, and refresh the plots. Wrapped by the caller so any
    failure here never kills training."""
    global _BCTX
    if _BCTX is None:
        _BCTX = bsp.load_test_context()
    device = trainer.device
    done = bsp.done_pairs(BSTRESS_CSV)

    # H1: use the model currently in memory (best H1 weights after fit())
    if (n, "H1") not in done:
        res = bsp.errors_from_pred(bsp.predict_test(trainer, device), _BCTX)
        bsp.append_result_row(BSTRESS_CSV, {"n_train": n, "loss": "H1", **res})
        print(f"[analysis] N={n} H1: mu_err={res['mu_error']:+.3f} "
              f"sd_err={res['sigma_error']:+.3f} KL={res['pdf_error_kl']:.5f}", flush=True)

    # L2: load this size's existing L2 checkpoint into the same model
    l2_ckpt = bsp.CKPT_L2.format(n=n)
    if (n, "L2") not in done and os.path.exists(l2_ckpt):
        bsp.load_weights(trainer.model, l2_ckpt, torch.device(device))
        res = bsp.errors_from_pred(bsp.predict_test(trainer, device), _BCTX)
        bsp.append_result_row(BSTRESS_CSV, {"n_train": n, "loss": "L2", **res})
        print(f"[analysis] N={n} L2: mu_err={res['mu_error']:+.3f} "
              f"sd_err={res['sigma_error']:+.3f} KL={res['pdf_error_kl']:.5f}", flush=True)
    elif not os.path.exists(l2_ckpt):
        print(f"[analysis] N={n} L2 checkpoint missing ({l2_ckpt}) -- L2 row skipped",
              flush=True)

    bsp.make_plots(BSTRESS_CSV, BSTRESS_DIR)
    print(f"[analysis] N={n} done -> {BSTRESS_CSV}", flush=True)


def evaluate_test(trainer):
    """Relative-L2 (mean) and relative-L1 (median metric) on the fixed test set."""
    device = trainer.device
    model = trainer.model
    model.eval(); model.to(device)
    ltc = trainer.latent_tokens_coord.to(device)
    u_std = trainer.u_std.to(device); u_mean = trainer.u_mean.to(device)
    all_rel_l1, rel_l2 = [], []
    with torch.no_grad():
        for x_b, y_b, coord_b, eg, dg in trainer.test_loader:
            x_b, y_b, coord_b = x_b.to(device), y_b.to(device), coord_b.to(device)
            if eg[0] is not None:
                eg = move_to_device(eg, device); dg = move_to_device(dg, device)
                pred = model(latent_tokens_coord=ltc, xcoord=coord_b, pndata=x_b,
                             encoder_nbrs=eg, decoder_nbrs=dg)
            else:
                pred = model(latent_tokens_coord=ltc, xcoord=coord_b, pndata=x_b,
                             encoder_nbrs=None, decoder_nbrs=None)
            pdn = pred * u_std + u_mean
            gdn = y_b * u_std + u_mean
            all_rel_l1.append(compute_batch_errors(gdn, pdn, trainer.metadata))
            diff = (pdn - gdn).reshape(pdn.shape[0], -1)
            den = gdn.reshape(gdn.shape[0], -1)
            rel_l2.append(torch.linalg.norm(diff, dim=1) /
                          (torch.linalg.norm(den, dim=1) + EPSILON))
    rel_l1 = compute_final_metric(torch.cat(all_rel_l1, dim=0))
    rel_l2 = torch.cat(rel_l2, dim=0).mean().item()
    return rel_l2, rel_l1


def done_sizes():
    done = {}
    if os.path.exists(RESULTS_CSV):
        with open(RESULTS_CSV) as f:
            for row in csv.DictReader(f):
                done[int(row["n_train"])] = (float(row["rel_l2"]), float(row["rel_l1"]))
    return done


def append_result(n, rel_l2, rel_l1, epochs):
    new = not os.path.exists(RESULTS_CSV)
    with open(RESULTS_CSV, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["n_train", "rel_l2", "rel_l1", "epochs", "timestamp"])
        w.writerow([n, f"{rel_l2:.8f}", f"{rel_l1:.8f}", epochs,
                    time.strftime("%Y-%m-%d %H:%M:%S")])


def build_arg(n):
    cfg = OmegaConf.to_container(OmegaConf.load(BASE_CONFIG), resolve=True)
    cfg["dataset"]["train_size"] = n
    cfg["dataset"]["val_size"] = VAL_SIZE
    cfg["dataset"]["test_size"] = TEST_SIZE
    cfg["dataset"]["fixed_val_split"] = True
    cfg["dataset"]["num_workers"] = 0
    cfg["dataset"]["batch_size"] = H1_BATCH_SIZE
    cfg["setup"]["train"] = True
    cfg["setup"]["test"] = True
    cfg["path"] = {
        "ckpt_path": f".ckpt/scaling_h1/ellipse_{n}.pt",
        "loss_path": f".loss/scaling_h1/ellipse_{n}.png",
        "result_path": f".results/scaling_h1/ellipse_{n}.png",
        "database_path": f".database/scaling_h1/ellipse_{n}.csv",
    }
    for p in cfg["path"].values():
        os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    arg = argparse.Namespace(**cfg)
    arg.datarow = {}
    return arg


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    done = done_sizes()

    for n in TRAIN_SIZES:
        if n in done:
            print(f"[skip] N={n} already done: L2={done[n][0]*100:.3f}% "
                  f"L1={done[n][1]*100:.3f}%", flush=True)
            continue

        print(f"\n===== H1 training N={n} =====", flush=True)
        arg = build_arg(n)
        trainer = StaticTrainer_VX_H1(arg, h1_k=H1_K, h1_grad_weight=H1_GRAD_WEIGHT)
        trainer.fit()  # resumes from this size's .resume checkpoint if present

        rel_l2, rel_l1 = evaluate_test(trainer)
        epochs = arg.optimizer["args"]["epoch"]
        print(f"[result] N={n}  rel_L2={rel_l2*100:.3f}%  rel_L1={rel_l1*100:.3f}%",
              flush=True)

        append_result(n, rel_l2, rel_l1, epochs)
        done[n] = (rel_l2, rel_l1)

        # incremental boundary-stress analysis (never allowed to kill training)
        try:
            analyze_size(n, trainer)
        except Exception as error:
            print(f"[analysis] WARNING: boundary-stress analysis for N={n} failed: "
                  f"{error!r} -- continuing training", flush=True)

        for suffix in (".resume", ".resume.tmp"):
            p = os.path.abspath(arg.path["ckpt_path"] + suffix)
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass

        del trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with open(DONE_MARKER, "w") as f:
        f.write("all H1 sizes complete\n")
    print("\n[ALL DONE] H1 scaling study complete.", flush=True)


if __name__ == "__main__":
    main()
