"""
infer_gaot.py -- CLUSTER stage: run the trained GAOT model on new Ansys cases
and compare its stress prediction against the Ansys solution.

Correct normalization is essential: the trained model expects inputs/outputs
scaled by the statistics of ITS training split. So this script builds a small
temporary combined dataset

        [ Ellipse.nc training split (first --train-size) | new cases ]

and loads it through the normal StaticTrainer_VX pipeline with train_size =
(training split) and test_size = (new cases). That reproduces the exact
training-time normalization and graph construction, after which we:

  * load the trained weights (with map_location, so it runs on CPU too),
  * forward the new cases through the model,
  * de-normalize the prediction to MPa,
  * report per-sample relative-L2 error and the median relative-L1 metric
    vs the Ansys `u`, and save predictions + errors.

Runs on CPU by default (a `small`/CPU partition) so it does NOT compete with a
running sgpu job. Use --device cuda:0 to run on a GPU node instead.

Usage (from the GAOT-old repo root, on a compute node):
    python pipeline/infer_gaot.py --cases-nc pipeline/runs/<name>/dataset.nc
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # the GAOT-old repo root (has src/, config/, .ckpt/, .results/)
sys.path.insert(0, str(ROOT))

from src.trainer.stat import StaticTrainer_VX, move_to_device  # noqa: E402
from src.trainer.utils.cal_metric import (  # noqa: E402
    compute_batch_errors, compute_final_metric,
)


def load_nc(path):
    ds = xr.open_dataset(path)
    x, c, u = ds["x"].values, ds["c"].values, ds["u"].values
    ds.close()
    return x, c, u


def build_combined(train_nc, train_size, cases_nc, out_nc):
    """Write [Ellipse train split | new cases] so the trainer reproduces the
    exact training normalization; returns (n_train, n_cases)."""
    xt, ct, ut = load_nc(train_nc)
    xc, cc, uc = load_nc(cases_nc)
    xt, ct, ut = xt[:train_size], ct[:train_size], ut[:train_size]
    x = np.concatenate([xt, xc], axis=0).astype("float32")
    c = np.concatenate([ct, cc], axis=0).astype("float32")
    u = np.concatenate([ut, uc], axis=0).astype("float32")
    ds = xr.Dataset(
        {
            "x": (("sample", "time", "node", "dim"), x),
            "c": (("sample", "time", "node", "chan_c"), c),
            "u": (("sample", "time", "node", "chan_u"), u),
        }
    )
    ds.to_netcdf(out_nc, engine="h5netcdf")
    return xt.shape[0], xc.shape[0]


def compute_stats(train_nc, train_size):
    """Per-channel mean/std of the training split -- the ONLY thing the trainer
    needs from the training data. Matches stat.py (np.std, ddof=0, no EPSILON;
    the trainer adds EPSILON itself)."""
    _, ct, ut = load_nc(train_nc)
    ut, ct = ut[:train_size], ct[:train_size]
    u_flat = ut.reshape(-1, ut.shape[-1])
    c_flat = ct.reshape(-1, ct.shape[-1])
    return {
        "u_mean": u_flat.mean(axis=0).astype("float32"),
        "u_std":  u_flat.std(axis=0).astype("float32"),
        "c_mean": c_flat.mean(axis=0).astype("float32"),
        "c_std":  c_flat.std(axis=0).astype("float32"),
    }


def build_combined_synthetic(cases_nc, stats, out_nc):
    """Fast path: instead of re-reading the whole Ellipse training set, prepend
    TWO tiny synthetic 'training' samples whose per-channel mean/std exactly equal
    the precomputed stats (values mu+sigma and mu-sigma). The trainer then derives
    the correct normalization from them, so the result is identical to the full
    combined dataset -- but without the 393 MB read or the 344 MB temp file.
    Returns (n_train=2, n_cases)."""
    xc, cc, uc = load_nc(cases_nc)
    n_pts = xc.shape[2]

    def synth(mean, std, n_chan):
        hi = np.broadcast_to(mean + std, (1, 1, n_pts, n_chan))
        lo = np.broadcast_to(mean - std, (1, 1, n_pts, n_chan))
        return np.concatenate([hi, lo], axis=0).astype("float32")

    u_syn = synth(stats["u_mean"], stats["u_std"], uc.shape[-1])
    c_syn = synth(stats["c_mean"], stats["c_std"], cc.shape[-1])
    x_syn = np.repeat(xc[:1], 2, axis=0).astype("float32")  # coords unused for stats

    x = np.concatenate([x_syn, xc], axis=0).astype("float32")
    c = np.concatenate([c_syn, cc], axis=0).astype("float32")
    u = np.concatenate([u_syn, uc], axis=0).astype("float32")
    ds = xr.Dataset(
        {
            "x": (("sample", "time", "node", "dim"), x),
            "c": (("sample", "time", "node", "chan_c"), c),
            "u": (("sample", "time", "node", "chan_u"), u),
        }
    )
    ds.to_netcdf(out_nc, engine="h5netcdf")
    return 2, xc.shape[0]


def load_weights(model, ckpt_path, device):
    """Load trained weights with map_location; strip any DDP 'module.' prefix."""
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  [warn] {len(missing)} missing keys (e.g. {list(missing)[:3]})")
    if unexpected:
        print(f"  [warn] {len(unexpected)} unexpected keys (e.g. {list(unexpected)[:3]})")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases-nc", required=True, help="dataset.nc from pipeline_run.py")
    ap.add_argument("--ckpt", default=str(ROOT / ".ckpt/time_indep/ellipse.pt"),
                    help="trained GAOT checkpoint")
    ap.add_argument("--config", default=str(ROOT / "config/examples/time_indep/ellipse.json"),
                    help="model/architecture config used for training")
    ap.add_argument("--train-nc", default=str(ROOT / ".results/Ellipse.nc"),
                    help="the dataset the model was trained on (for normalization)")
    ap.add_argument("--train-size", type=int, default=5997,
                    help="training-split size used at train time (ellipse.json)")
    ap.add_argument("--out-dir", default=str(ROOT / ".results/pipeline_infer"))
    ap.add_argument("--work-dir", default=None, help="scratch dir for the combined nc")
    ap.add_argument("--device", default="cpu", help="cpu (default) or cuda:0")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--norm-stats", default=str(ROOT / ".results/pipeline_infer/norm_stats.npz"),
                    help="cached normalization stats (.npz). Computed from --train-nc "
                         "the first time and reused after (fast path, no Ellipse.nc read). "
                         "Set to '' to force the full re-read every time.")
    ap.add_argument("--only-save-stats", action="store_true",
                    help="just compute + cache the normalization stats and exit (no inference).")
    args = ap.parse_args()

    # --- fast normalization: compute stats once, cache to a tiny .npz, reuse ---
    if args.only_save_stats:
        p = Path(args.norm_stats)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, **compute_stats(args.train_nc, args.train_size))
        print(f"saved normalization stats -> {p}")
        return

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    work = Path(args.work_dir) if args.work_dir else out_dir
    work.mkdir(parents=True, exist_ok=True)
    combined = work / "_combined_infer.nc"

    if args.norm_stats:
        stats_path = Path(args.norm_stats)
        if not stats_path.exists():
            print(f"[1/4] caching normalization stats (one-time) -> {stats_path} ...")
            stats_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(stats_path, **compute_stats(args.train_nc, args.train_size))
        else:
            print(f"[1/4] using cached normalization stats {stats_path} (fast path)")
        stats = dict(np.load(stats_path))
        n_train, n_cases = build_combined_synthetic(args.cases_nc, stats, combined)
    else:
        print(f"[1/4] building combined dataset for correct normalization ...")
        n_train, n_cases = build_combined(args.train_nc, args.train_size,
                                          args.cases_nc, combined)
    print(f"      train(norm ref)={n_train}  +  new cases={n_cases}")

    base = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    base["setup"]["train"] = False
    base["setup"]["test"] = True
    base["setup"]["ckpt"] = False          # we load weights manually (map_location)
    base["setup"]["distributed"] = False
    base["setup"]["device"] = args.device
    base["dataset"]["name"] = combined.stem
    base["dataset"]["base_path"] = str(work) + "/"
    base["dataset"]["train_size"] = n_train
    base["dataset"]["val_size"] = 0
    base["dataset"]["test_size"] = n_cases
    base["dataset"]["num_workers"] = 0
    if args.batch_size:
        base["dataset"]["batch_size"] = args.batch_size
    arg = argparse.Namespace(**base)
    arg.datarow = {}

    print(f"[2/4] loading model + data on {args.device} ...")
    t0 = time.perf_counter()
    trainer = StaticTrainer_VX(arg)
    load_weights(trainer.model, args.ckpt, torch.device(args.device))
    print(f"      ready in {time.perf_counter() - t0:.1f}s")

    print(f"[3/4] predicting {n_cases} cases ...")
    model = trainer.model.to(trainer.device)
    model.eval()
    dev = trainer.device
    is_cuda = (getattr(dev, "type", None) == "cuda") or ("cuda" in str(dev))
    u_mean = trainer.u_mean.to(dev)
    u_std = trainer.u_std.to(dev)
    ltc = trainer.latent_tokens_coord.to(dev)

    def forward_batch(x_b, y_b, coord_b, eg, dg):
        """One batch forward on `dev`; returns denormalized (pred, ground-truth) in MPa."""
        x_b, y_b, coord_b = x_b.to(dev), y_b.to(dev), coord_b.to(dev)
        if eg[0] is not None:
            eg_d = move_to_device(eg, dev)
            dg_d = move_to_device(dg, dev)
            pred = model(latent_tokens_coord=ltc, xcoord=coord_b, pndata=x_b,
                         encoder_nbrs=eg_d, decoder_nbrs=dg_d)
        else:
            pred = model(latent_tokens_coord=ltc, xcoord=coord_b, pndata=x_b,
                         encoder_nbrs=None, decoder_nbrs=None)
        return pred * u_std + u_mean, y_b * u_std + u_mean

    # Materialize batches so the GPU input (incl. neighbor graphs) is already built;
    # the timed section then measures ONLY the GAOT forward prediction on the device.
    batches = list(trainer.test_loader)

    # GPU warm-up pass (kernel autotune / cuDNN) so the timed run is steady-state.
    if batches:
        with torch.no_grad():
            forward_batch(*batches[0])
        if is_cuda:
            torch.cuda.synchronize(dev)

    gpu_preds, gpu_gts = [], []
    if is_cuda:
        torch.cuda.synchronize(dev)
    t_pred = time.perf_counter()               # pure forward-prediction time on the device
    with torch.no_grad():
        for x_b, y_b, coord_b, eg, dg in batches:
            pdn, gdn = forward_batch(x_b, y_b, coord_b, eg, dg)
            gpu_preds.append(pdn)
            gpu_gts.append(gdn)
    if is_cuda:
        torch.cuda.synchronize(dev)            # wait for all async GPU work before stopping
    pred_time = time.perf_counter() - t_pred

    # transfer + metrics AFTER the timer (not part of the GPU prediction time)
    preds, gts, rel_l2 = [], [], []
    rel_l1_chunks = []
    for pdn, gdn in zip(gpu_preds, gpu_gts):
        preds.append(pdn.cpu().numpy())
        gts.append(gdn.cpu().numpy())
        rel_l1_chunks.append(compute_batch_errors(gdn, pdn, trainer.metadata))
        diff = (pdn - gdn).reshape(pdn.shape[0], -1)
        den = gdn.reshape(gdn.shape[0], -1)
        rel_l2.append(
            (torch.linalg.norm(diff, dim=1)
             / (torch.linalg.norm(den, dim=1) + 1e-10)).cpu().numpy()
        )

    preds = np.concatenate(preds, axis=0)
    gts = np.concatenate(gts, axis=0)
    rel_l2 = np.concatenate(rel_l2, axis=0)
    rel_l1 = compute_final_metric(torch.cat(rel_l1_chunks, dim=0))

    np.savez_compressed(out_dir / "predictions.npz",
                        u_pred=preds, u_ansys=gts, rel_l2=rel_l2)
    with open(out_dir / "per_sample_error.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample", "rel_l2_percent"])
        for i, e in enumerate(rel_l2):
            w.writerow([i, f"{e * 100:.4f}"])

    per_case = pred_time / max(n_cases, 1)
    gpu_name = (torch.cuda.get_device_name(dev) if is_cuda else "cpu")
    timing = {
        "device": str(args.device),
        "gpu_name": gpu_name,
        "n_cases": int(n_cases),
        "total_prediction_seconds": float(pred_time),
        "per_case_seconds": float(per_case),
        "per_case_ms": float(per_case * 1000.0),
        "note": "pure GAOT forward prediction on the device for all N cases "
                "(input/graphs pre-built; warm-up excluded; CUDA-synchronized). "
                "per_case = total / N.",
    }
    import json as _json
    with open(out_dir / "timing.json", "w") as f:
        _json.dump(timing, f, indent=2)

    print(f"[4/4] done. {n_cases} cases")
    print(f"      GAOT GPU prediction ({gpu_name}): "
          f"total {pred_time:.4f} s   per-case {per_case*1000:.3f} ms  "
          f"(= total / N={n_cases})")
    print(f"      saved timing -> {out_dir / 'timing.json'}")
    print(f"      (setup/graph-build time was reported in [2/4] 'ready in ...')")
    print(f"      relative-L2 error vs Ansys:  mean={rel_l2.mean()*100:.3f}%  "
          f"median={np.median(rel_l2)*100:.3f}%  max={rel_l2.max()*100:.3f}%")
    print(f"      relative-L1 (median metric): {rel_l1*100:.3f}%")
    print(f"      saved -> {out_dir/'predictions.npz'}, {out_dir/'per_sample_error.csv'}")
    try:
        os.remove(combined)
    except OSError:
        pass


if __name__ == "__main__":
    main()
