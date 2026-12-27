"""
scaling_study.py
----------------
Learning-curve study on the Ellipse (plate-with-hole stress) dataset.

For each training-set size N in TRAIN_SIZES, train GAOT (goat2d_vx) for the full
epoch budget on the FIRST N cases, holding the validation (1000) and test (1000)
sets fixed across all runs, then evaluate the test set with two metrics:
    * relative L2 : mean_s ||pred - gt||_2 / ||gt||_2   (de-normalized, all nodes/channels)
    * relative L1 : the framework's median relative-L1 metric
Results are appended to a CSV after every size (so progress survives a walltime
kill), and a "relative error vs #training-samples" plot is regenerated each time.

Resumability (for the auto-chained SLURM job):
    * Sizes already recorded in the CSV are skipped.
    * The in-progress size resumes from its own per-size .resume checkpoint
      (each size uses a distinct ckpt path), so an interrupted training continues
      from the last saved epoch on the next job in the chain.

Run:  python -u scaling_study.py
"""

import os
import csv
import time
import argparse

import torch
from omegaconf import OmegaConf

from src.trainer.stat import StaticTrainer_VX, move_to_device
from src.trainer.utils.cal_metric import compute_batch_errors, compute_final_metric

EPSILON = 1e-10

# --- study configuration ---------------------------------------------------
BASE_CONFIG = "config/examples/time_indep/ellipse.json"
TRAIN_SIZES = [100, 250, 500, 1000, 2000, 4000, 5000, 5997]
VAL_SIZE = 1000
TEST_SIZE = 1000

RESULTS_DIR = ".results/scaling"
RESULTS_CSV = os.path.join(RESULTS_DIR, "scaling_results.csv")
PLOT_PATH = os.path.join(RESULTS_DIR, "l2_error_vs_trainsize.png")
DONE_MARKER = os.path.join(RESULTS_DIR, "ALL_DONE")


def evaluate_test(trainer):
    """Run the trained model on the fixed test set; return (relative_l2, relative_l1).

    relative_l2 : mean over test samples of ||pred - gt||_2 / ||gt||_2 on the
                  de-normalized (physical-unit) stress fields over all nodes/channels.
    relative_l1 : the framework's median relative-L1 metric (same as trainer.test()).
    """
    device = trainer.device
    model = trainer.model
    model.eval()
    model.to(device)
    latent_tokens_coord = trainer.latent_tokens_coord.to(device)
    u_std = trainer.u_std.to(device)
    u_mean = trainer.u_mean.to(device)

    all_rel_l1 = []
    rel_l2_per_sample = []
    with torch.no_grad():
        for x_batch, y_batch, coord_batch, enc_g, dec_g in trainer.test_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            coord_batch = coord_batch.to(device)
            if enc_g[0] is not None:
                enc_g = move_to_device(enc_g, device)
                dec_g = move_to_device(dec_g, device)
                pred = model(latent_tokens_coord=latent_tokens_coord, xcoord=coord_batch,
                             pndata=x_batch, encoder_nbrs=enc_g, decoder_nbrs=dec_g)
            else:
                pred = model(latent_tokens_coord=latent_tokens_coord, xcoord=coord_batch,
                             pndata=x_batch, encoder_nbrs=None, decoder_nbrs=None)

            pred_dn = pred * u_std + u_mean
            gt_dn = y_batch * u_std + u_mean

            all_rel_l1.append(compute_batch_errors(gt_dn, pred_dn, trainer.metadata))

            diff = (pred_dn - gt_dn).reshape(pred_dn.shape[0], -1)
            gtr = gt_dn.reshape(gt_dn.shape[0], -1)
            num = torch.linalg.norm(diff, dim=1)
            den = torch.linalg.norm(gtr, dim=1) + EPSILON
            rel_l2_per_sample.append(num / den)

    rel_l1 = compute_final_metric(torch.cat(all_rel_l1, dim=0))
    rel_l2 = torch.cat(rel_l2_per_sample, dim=0).mean().item()
    return rel_l2, rel_l1


def done_sizes():
    """Return {n_train: (rel_l2, rel_l1)} for sizes already completed."""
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
    """Build a run argument namespace for a given training-set size N."""
    cfg = OmegaConf.to_container(OmegaConf.load(BASE_CONFIG), resolve=True)
    cfg["dataset"]["train_size"] = n
    cfg["dataset"]["val_size"] = VAL_SIZE
    cfg["dataset"]["test_size"] = TEST_SIZE
    cfg["dataset"]["fixed_val_split"] = True   # keep val/test identical across sizes
    cfg["dataset"]["num_workers"] = 0
    cfg["setup"]["train"] = True
    cfg["setup"]["test"] = True
    # per-size output paths so each size keeps its own resume checkpoint
    cfg["path"] = {
        "ckpt_path": f".ckpt/scaling/ellipse_{n}.pt",
        "loss_path": f".loss/scaling/ellipse_{n}.png",
        "result_path": f".results/scaling/ellipse_{n}.png",
        "database_path": f".database/scaling/ellipse_{n}.csv",
    }
    for p in cfg["path"].values():
        os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    arg = argparse.Namespace(**cfg)
    arg.datarow = {}
    return arg


def make_plot(done):
    if not done:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ns = sorted(done)
    l2 = [done[n][0] * 100 for n in ns]
    l1 = [done[n][1] * 100 for n in ns]

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(ns, l2, "o-", color="#1f77b4", label="Relative L2 error")
    ax.plot(ns, l1, "s--", color="#d62728", label="Relative L1 error (median)")
    ax.set_xscale("log")
    ax.set_xlabel("Number of training samples")
    ax.set_ylabel("Test error (%)")
    ax.set_title("GAOT Ellipse: test error vs. number of training samples")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend()
    for n, y in zip(ns, l2):
        ax.annotate(f"{y:.2f}%", (n, y), textcoords="offset points",
                    xytext=(0, 7), fontsize=8, ha="center", color="#1f77b4")
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=200)
    plt.close(fig)
    print(f"[plot] wrote {PLOT_PATH}", flush=True)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    done = done_sizes()

    for n in TRAIN_SIZES:
        if n in done:
            print(f"[skip] N={n} already done: "
                  f"L2={done[n][0]*100:.3f}%  L1={done[n][1]*100:.3f}%", flush=True)
            continue

        print(f"\n===== training N={n} =====", flush=True)
        arg = build_arg(n)
        trainer = StaticTrainer_VX(arg)
        trainer.fit()  # resumes from this size's .resume checkpoint if present

        rel_l2, rel_l1 = evaluate_test(trainer)
        epochs = arg.optimizer["args"]["epoch"]
        print(f"[result] N={n}  rel_L2={rel_l2*100:.3f}%  rel_L1={rel_l1*100:.3f}%", flush=True)

        append_result(n, rel_l2, rel_l1, epochs)
        done[n] = (rel_l2, rel_l1)
        make_plot(done)  # refresh the curve after every completed size

        # drop this size's resume checkpoint (training finished) to save space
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

    make_plot(done)
    with open(DONE_MARKER, "w") as f:
        f.write("all sizes complete\n")
    print("\n[ALL DONE] scaling study complete.", flush=True)


if __name__ == "__main__":
    main()
