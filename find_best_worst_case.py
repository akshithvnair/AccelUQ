"""
find_best_worst_case.py
-----------------------
Find the test cases with the LOWEST and HIGHEST per-case relative-L2 error under
the trained GAOT model used for Monte Carlo (.ckpt/time_indep/ellipse.pt), over
the fixed 1000-sample test set, and reconstruct each one's ellipse geometry
(a, b, xh, yh in mm) from its hole-boundary nodes.

These two geometries become the "best case" (least L2) and "worst case" (most
L2) means for the 20-scenario Monte Carlo study.

Reconstruction: coords in Ellipse.nc are normalized by the 50 mm plate; the hole
boundary is the nodes with |signed distance| ~ 0. For an axis-aligned ellipse,
    xh = (x_max + x_min)/2,  a = (x_max - x_min)/2   (and likewise y -> yh, b)
over the boundary nodes, times 50 mm.

Run on the cluster (GPU):
    /home/apps/MLDL/DL-CondaPy3/envs/Pytorch-gpu/bin/python find_best_worst_case.py
"""

import argparse

import numpy as np
import torch
import xarray as xr

import boundary_stress_pipeline as bsp

PLATE_MM = 50.0        # Ellipse.nc coords are normalized by the plate size
BOUNDARY_TOL = 2e-3    # |signed distance| below this = on the hole boundary


def per_case_rel_l2(pred, true):
    """pred, true: (S, N, 3) MPa -> (S,) relative-L2 error per case."""
    diff = (pred - true).reshape(pred.shape[0], -1)
    den = true.reshape(true.shape[0], -1)
    num = np.linalg.norm(diff, axis=1)
    return num / (np.linalg.norm(den, axis=1) + 1e-12)


def reconstruct_geometry(coords, c):
    """coords: (N, 2) normalized [0,1]; c: (N,) signed distance.
    Return (a, b, xh, yh) in mm from the hole-boundary nodes."""
    mask = np.abs(c) < BOUNDARY_TOL
    if mask.sum() < 4:
        mask = c <= (c.min() + BOUNDARY_TOL)
    bx = coords[mask, 0] * PLATE_MM
    by = coords[mask, 1] * PLATE_MM
    xh = 0.5 * (bx.max() + bx.min())
    a = 0.5 * (bx.max() - bx.min())
    yh = 0.5 * (by.max() + by.min())
    b = 0.5 * (by.max() - by.min())
    return float(a), float(b), float(xh), float(yh)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=".ckpt/time_indep/ellipse.pt",
                    help="trained GAOT checkpoint (the Monte Carlo model).")
    ap.add_argument("--train-size", type=int, default=5997,
                    help="normalization train-split size (match the MC infer).")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ds = xr.open_dataset(bsp.TRAIN_NC)
    x_all = ds["x"].values; c_all = ds["c"].values; u_all = ds["u"].values
    ds.close()
    T = bsp.TEST_SIZE
    coords = x_all[-T:, 0]          # (S, N, 2)
    cfield = c_all[-T:, 0, :, 0]    # (S, N)
    u_true = u_all[-T:, 0]          # (S, N, 3) MPa

    trainer = bsp.build_trainer(args.train_size, args.device)
    bsp.load_weights(trainer.model, args.ckpt, torch.device(args.device))
    pred = bsp.predict_test(trainer, args.device)   # (S, N, 3) MPa

    rl2 = per_case_rel_l2(pred, u_true)
    i_best = int(np.argmin(rl2))
    i_worst = int(np.argmax(rl2))

    print(f"test cases: {T}   model: {args.ckpt}")
    print(f"per-case rel-L2:  min={rl2.min()*100:.3f}%  max={rl2.max()*100:.3f}%  "
          f"mean={rl2.mean()*100:.3f}%")
    for tag, i in (("BEST  (least L2)", i_best), ("WORST (most L2)", i_worst)):
        a, b, xh, yh = reconstruct_geometry(coords[i], cfield[i])
        print(f"{tag}: test_index={i}  rel_L2={rl2[i]*100:.4f}%  ->  "
              f"a={a:.4f}  b={b:.4f}  xh={xh:.4f}  yh={yh:.4f}  (mm)")


if __name__ == "__main__":
    main()
