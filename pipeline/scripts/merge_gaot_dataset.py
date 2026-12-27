"""
merge_gaot_dataset.py
---------------------
Stack the per-case samples written by ``build_gaot_dataset.py`` into a single
GAOT / rigno elasticity NetCDF file (``Elasticity.nc``).

Output variables (matching the reference elasticity dataset):
    x : (num_samples, 1, num_points, 2)   coordinates in [0, 1]
    c : (num_samples, 1, num_points, 1)   signed distance to the hole
    u : (num_samples, 1, num_points, 3)   stress components [sxx, syy, sxy] (raw MPa)

Samples are shuffled (seeded) so the sequential train/val/test split in GAOT
mixes ellipses and circles.

Usage:
    python scripts/merge_gaot_dataset.py
    python scripts/merge_gaot_dataset.py --parts results/gaot_parts \
        --output results/Elasticity.nc --seed 42
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import xarray as xr


def main():
    parser = argparse.ArgumentParser(description="Merge per-case GAOT samples into Elasticity.nc")
    parser.add_argument("--parts", type=Path, default=Path("results/gaot_parts"))
    parser.add_argument("--output", type=Path, default=Path("results/Elasticity.nc"))
    parser.add_argument("--seed", type=int, default=42, help="Shuffle seed for the sample order.")
    args = parser.parse_args()

    files = sorted(glob.glob(str(args.parts / "case_*.npz")))
    if not files:
        raise SystemExit(f"no per-case files found in {args.parts}")

    case_ids, xs, cs, us = [], [], [], []
    n_points = None
    for path in files:
        data = np.load(path)
        x, c, u = data["x"], data["c"], data["u"]
        if n_points is None:
            n_points = x.shape[0]
        if x.shape[0] != n_points:
            print(f"  skipping {path}: {x.shape[0]} points != {n_points}")
            continue
        case_ids.append(int(data["case_id"]))
        xs.append(x)
        cs.append(c)
        us.append(u)

    x_arr = np.stack(xs).astype(np.float32)   # (N, P, 2)
    c_arr = np.stack(cs).astype(np.float32)   # (N, P, 1)
    u_arr = np.stack(us).astype(np.float32)   # (N, P, 3)
    n = x_arr.shape[0]

    # Shuffle sample order (mix ellipses/circles for the sequential GAOT split).
    order = np.random.default_rng(args.seed).permutation(n)
    x_arr, c_arr, u_arr = x_arr[order], c_arr[order], u_arr[order]
    ordered_ids = np.asarray(case_ids)[order]

    # Insert the singleton time axis -> (N, 1, P, C).
    x_arr = x_arr[:, None]
    c_arr = c_arr[:, None]
    u_arr = u_arr[:, None]

    ds = xr.Dataset(
        {
            "x": (("sample", "time", "node", "dim"), x_arr),
            "c": (("sample", "time", "node", "chan_c"), c_arr),
            "u": (("sample", "time", "node", "chan_u"), u_arr),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Write with whichever NetCDF engine is available.  h5netcdf is preferred:
    # it needs only an h5py wheel (no HDF5 build) and produces the same
    # HDF5-based NetCDF4 as the reference elasticity file.
    last_error = None
    for engine in ("h5netcdf", "netcdf4", "scipy"):
        try:
            ds.to_netcdf(args.output, engine=engine)
            print(f"  wrote via engine: {engine}")
            break
        except Exception as error:  # try the next engine
            last_error = error
    else:
        raise RuntimeError(f"no NetCDF engine worked; last error: {last_error!r}")

    print(f"Wrote {args.output}")
    print(f"  samples      : {n}")
    print(f"  points/case  : {n_points}")
    print(f"  x  shape {x_arr.shape}  range [{x_arr.min():.4f}, {x_arr.max():.4f}]")
    print(f"  c  shape {c_arr.shape}  range [{c_arr.min():.4f}, {c_arr.max():.4f}]")
    print(f"  u  shape {u_arr.shape}  range [{u_arr.min():.4f}, {u_arr.max():.4f}]")
    suggested_train = int(n * 0.75)
    suggested_val = int(n * 0.125)
    suggested_test = n - suggested_train - suggested_val
    print(f"  suggested split -> train {suggested_train} / val {suggested_val} / test {suggested_test}")
    print(f"  (place at your config's base_path and set dataset.name = the file stem)")


if __name__ == "__main__":
    main()
