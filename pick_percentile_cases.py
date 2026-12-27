"""
pick_percentile_cases.py
------------------------
Task 2, stage 0 (GPU): choose the Monte Carlo base geometries by PERCENTILE of the
per-case field relative-L2 error over the fixed 1000-sample test set, under the
Monte Carlo GAOT model (.ckpt/time_indep/ellipse.pt).

Percentile convention: the 0th percentile is the BEST case (0% of cases are better,
i.e. the smallest L2 error) and the 100th percentile is the WORST case (largest L2).

For each requested percentile p we:
  * find the test case whose per-case L2 error sits at that percentile,
  * reconstruct its ellipse geometry a, b, xh, yh (mm) from the hole-boundary nodes,
  * use (a, b, xh, yh) as the MEANS of the input Normals, and set each std to a FIXED
    percentage of its own mean (distinct per parameter, each < 5%):
        std_a = 2.0% of a,  std_b = 3.0% of b,  std_x = 4.0% of xh,  std_y = 4.5% of yh
    (the same percentages are used for every percentile case, as required).

Outputs (under pipeline/):
  pipeline/mc_dists/pctNNN.json      -- {a,b,x,y: {mean, std}} for montecarlo_run_shakti
  pipeline/percentile_cases.csv      -- percentile, rank, test_index, a,b,xh,yh,
                                        rel_l2_percent, std_a, std_b, std_x, std_y

Run on a GPU node (sgpu):  python pick_percentile_cases.py
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import boundary_stress_pipeline as bsp
from find_best_worst_case import per_case_rel_l2, reconstruct_geometry

HERE = Path(__file__).resolve().parent
OUT_DIST = HERE / "pipeline" / "mc_dists"
OUT_CSV = HERE / "pipeline" / "percentile_cases.csv"

# requested percentiles of the per-case L2 error (0 = best, 100 = worst)
PERCENTILES = [0, 20, 25, 30, 45, 50, 60, 75, 80, 100]

# std of each input Normal as a fraction of its own mean (distinct, each < 5%)
STD_FRAC = {"a": 0.020, "b": 0.030, "x": 0.040, "y": 0.045}


def percentile_index(sorted_order, p, n):
    """Index (into the original array) of the case at percentile p (0..100),
    where rank 0 is the smallest L2 (best) and rank n-1 the largest (worst)."""
    rank = int(round(p / 100.0 * (n - 1)))
    return int(sorted_order[rank]), rank


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=".ckpt/time_indep/ellipse.pt",
                    help="trained GAOT checkpoint (the Monte Carlo model).")
    ap.add_argument("--train-size", type=int, default=5997,
                    help="normalization train-split size (match the MC infer).")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--percentiles", default=None,
                    help="comma list overriding the default set, e.g. 0,50,100")
    args = ap.parse_args()

    pcts = ([int(x) for x in args.percentiles.split(",")]
            if args.percentiles else list(PERCENTILES))

    # --- load the fixed test set (geometry + Ansys ground truth) ---
    import xarray as xr
    ds = xr.open_dataset(bsp.TRAIN_NC)
    x_all = ds["x"].values; c_all = ds["c"].values; u_all = ds["u"].values
    ds.close()
    T = bsp.TEST_SIZE
    coords = x_all[-T:, 0]          # (S, N, 2) normalized [0,1]
    cfield = c_all[-T:, 0, :, 0]    # (S, N) signed distance
    u_true = u_all[-T:, 0]          # (S, N, 3) MPa

    # --- GAOT prediction on the test set (GPU) -> per-case L2 ---
    print(f"device={args.device}  test cases={T}  ckpt={args.ckpt}")
    trainer = bsp.build_trainer(args.train_size, args.device)
    bsp.load_weights(trainer.model, args.ckpt, torch.device(args.device))
    pred = bsp.predict_test(trainer, args.device)        # (S, N, 3) MPa
    rl2 = per_case_rel_l2(pred, u_true)                  # (S,) fraction
    order = np.argsort(rl2)                              # ascending: best -> worst
    print(f"per-case rel-L2:  min={rl2.min()*100:.3f}%  "
          f"median={np.median(rl2)*100:.3f}%  max={rl2.max()*100:.3f}%")

    OUT_DIST.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in pcts:
        idx, rank = percentile_index(order, p, T)
        a, b, xh, yh = reconstruct_geometry(coords[idx], cfield[idx])
        means = {"a": a, "b": b, "x": xh, "y": yh}
        dist = {k: {"mean": float(means[k]),
                    "std": float(STD_FRAC[k] * means[k])} for k in ("a", "b", "x", "y")}
        name = f"pct{p:03d}"
        with open(OUT_DIST / f"{name}.json", "w") as f:
            json.dump(dist, f, indent=2)
        l2pct = float(rl2[idx] * 100.0)
        rows.append({
            "percentile": p, "rank": rank, "test_index": idx,
            "a": round(a, 4), "b": round(b, 4), "xh": round(xh, 4), "yh": round(yh, 4),
            "rel_l2_percent": round(l2pct, 4),
            "std_a": round(dist["a"]["std"], 4), "std_b": round(dist["b"]["std"], 4),
            "std_x": round(dist["x"]["std"], 4), "std_y": round(dist["y"]["std"], 4),
        })
        print(f"  p{p:>3}  rank={rank:>4}  test_idx={idx:>4}  L2={l2pct:6.3f}%  "
              f"a={a:6.3f} b={b:6.3f} xh={xh:6.3f} yh={yh:6.3f}  -> {name}.json")

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\nstd fractions of mean: {STD_FRAC}")
    print(f"saved {len(rows)} dist files -> {OUT_DIST}")
    print(f"saved summary -> {OUT_CSV}")


if __name__ == "__main__":
    main()
