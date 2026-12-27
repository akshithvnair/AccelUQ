"""
pipeline_run.py -- LOCAL Ansys stage of the GAOT automation pipeline.

Given a number of samples N (asked interactively, or via --num-samples), this:

  1. Generates N valid random ellipse geometries on the fixed 50x50 mm plate.
     Each of (a, b, x, y) is drawn uniformly in its allowed range and the case
     is REJECTION-SAMPLED (resampled) until the ellipse fits inside the plate,
     so no samples are ever lost.
  2. For each geometry, meshes the plate at MESH_SIZE = 1.0 mm (the mesh the
     trained GAOT model was built on) and solves the static elasticity problem
     in Ansys MAPDL.
  3. Samples a fixed 2048 nodes per case (all hole-edge nodes + reproducible
     interior draw), records the normalized coords `x`, the signed-distance
     input feature `c`, and the Ansys stress solution `u = [sxx, syy, sxy]`.
  4. Writes a GAOT-format NetCDF (`dataset.nc`) with variables x (N,1,2048,2),
     c (N,1,2048,1), u (N,1,2048,3) -- directly compatible with the GAOT
     `rigno-unstructured/ellipse` loader -- plus per-case .npz for resumability.

The Ansys solution lives in `u`. Upload `dataset.nc` to the cluster and run
`infer_gaot.py` there to have the trained GAOT model predict `u` from (x, c)
and compare against this Ansys ground truth.

Usage (interactive):   python pipeline_run.py
Usage (scripted):      python pipeline_run.py -n 1000 --name study1 --nproc 2
"""

import argparse
import csv
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "scripts"))

from plate_hole_fea.config import DATASET, PLATE  # noqa: E402
from plate_hole_fea.geometry import validate_geometry  # noqa: E402
import build_gaot_dataset as bgd  # noqa: E402  (reuse solve/sample/launch helpers)

MESH_SIZE = bgd.MESH_SIZE   # 1.0 mm -- matches the trained GAOT model
N_POINTS = bgd.N_POINTS     # 2048 nodes per case

GEOMETRY_FIELDS = ["case_id", "width", "height", "x", "y", "a", "b", "shape"]


def sample_valid_case(rng, case_id):
    """Draw a random ellipse (a, b, x, y); resample until it fits the plate."""
    center_min, center_max = DATASET.center_range
    axis_min, axis_max = DATASET.semi_axis_range
    for _ in range(DATASET.max_attempts_per_case):
        case = {
            "case_id": int(case_id),
            "width": PLATE.width,
            "height": PLATE.height,
            "x": rng.uniform(center_min, center_max),
            "y": rng.uniform(center_min, center_max),
            "a": rng.uniform(axis_min, axis_max),
            "b": rng.uniform(axis_min, axis_max),
            "shape": "ellipse",
        }
        try:
            validate_geometry(case)
            return case
        except ValueError:
            continue
    raise RuntimeError(f"could not sample a valid geometry for case {case_id}")


def generate_geometries(n, seed):
    rng = random.Random(seed)
    return [sample_valid_case(rng, i + 1) for i in range(n)]


def write_geometry_csv(cases, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=GEOMETRY_FIELDS)
        writer.writeheader()
        writer.writerows(cases)


def write_gaot_nc(path, xs, cs, us):
    """Stack per-case arrays into a GAOT-format NetCDF (sample,time,node,chan)."""
    import xarray as xr

    x = np.stack(xs)[:, None].astype("float32")   # (N,1,P,2)
    c = np.stack(cs)[:, None].astype("float32")   # (N,1,P,1)
    u = np.stack(us)[:, None].astype("float32")   # (N,1,P,3)
    ds = xr.Dataset(
        {
            "x": (("sample", "time", "node", "dim"), x),
            "c": (("sample", "time", "node", "chan_c"), c),
            "u": (("sample", "time", "node", "chan_u"), u),
        }
    )
    last_error = None
    for engine in ("h5netcdf", "netcdf4", "scipy"):
        try:
            ds.to_netcdf(path, engine=engine)
            return engine
        except Exception as error:  # try next engine
            last_error = error
    raise RuntimeError(f"no NetCDF engine worked; last error: {last_error!r}")


def solve_all_cases(cases, parts_dir, launch_args, case_timeout, restart_every=200):
    """Mesh+solve every case in MAPDL, writing/reusing per-case .npz. Robust to
    MAPDL hangs/crashes via the same watchdog+restart logic as build_gaot_dataset."""
    from ansys.mapdl.core.errors import MapdlExitedError

    mapdl = bgd.launch_mapdl_from_args(launch_args)
    since_restart = 0
    done = failed = reused = 0
    mesh_total = solve_total = 0.0   # summed over successfully solved cases
    try:
        for case in cases:
            cid = int(case["case_id"])
            out_path = parts_dir / f"case_{cid:05d}.npz"
            if out_path.exists():
                reused += 1
                continue
            if since_restart >= restart_every:
                mapdl = bgd.restart_mapdl(mapdl, launch_args)
                since_restart = 0
            print(f"  case {cid:5d} (a={case['a']:.2f} b={case['b']:.2f} "
                  f"x={case['x']:.2f} y={case['y']:.2f}) -- solving", flush=True)
            try:
                coords, c, u, meta = bgd.build_case_sample_with_timeout(
                    mapdl, case, launch_args, case_timeout
                )
                np.savez_compressed(
                    out_path, case_id=cid, x=coords, c=c, u=u,
                    n_total_nodes=meta["n_total_nodes"],
                    n_valid_nodes=meta["n_valid_nodes"],
                    mesh_time_sec=meta["mesh_time_sec"],
                    solve_time_sec=meta["solve_time_sec"],
                )
                mesh_total += meta["mesh_time_sec"]
                solve_total += meta["solve_time_sec"]
                done += 1
                since_restart += 1
            except bgd.CaseTimeoutError as error:
                print(f"    WATCHDOG case {cid}: {error!r}")
                bgd.hard_kill_mapdl(mapdl)
                mapdl = bgd.restart_mapdl(mapdl, launch_args)
                since_restart = 0
                failed += 1
            except MapdlExitedError:
                print(f"    MAPDL crashed on case {cid}; restarting")
                mapdl = bgd.restart_mapdl(mapdl, launch_args)
                since_restart = 0
                failed += 1
            except Exception as error:
                print(f"    ERROR case {cid}: {error!r}; restarting")
                mapdl = bgd.restart_mapdl(mapdl, launch_args)
                since_restart = 0
                failed += 1
    finally:
        try:
            mapdl.exit(force=True)
        except Exception:
            pass
    timing = {"mesh_total_sec": mesh_total, "solve_total_sec": solve_total}
    return done, failed, reused, timing


def print_ansys_timing(timing, done, wall_sec):
    """Print the mesh/solve time breakdown: total over all solved cases and the
    per-sample average. ``wall_sec`` is the full stage wall time (includes MAPDL
    launch, post-processing/extraction, I/O) for reference."""
    mesh_t = timing["mesh_total_sec"]
    solve_t = timing["solve_total_sec"]
    n = max(done, 1)
    print("  --- Ansys timing (summed over solved cases) ---")
    print(f"    meshing   : total {mesh_t:8.2f} s   per-sample {mesh_t / n:7.3f} s")
    print(f"    solving   : total {solve_t:8.2f} s   per-sample {solve_t / n:7.3f} s")
    print(f"    mesh+solve: total {mesh_t + solve_t:8.2f} s   "
          f"per-sample {(mesh_t + solve_t) / n:7.3f} s")
    other = wall_sec - mesh_t - solve_t
    print(f"    wall total: {wall_sec:8.2f} s  (launch + extract/sample + I/O "
          f"overhead ~ {other:.1f} s)")


def collect_parts(cases, parts_dir):
    """Load solved per-case arrays in case order (skipping any that failed)."""
    xs, cs, us, ids = [], [], [], []
    for case in cases:
        cid = int(case["case_id"])
        p = parts_dir / f"case_{cid:05d}.npz"
        if not p.exists():
            continue
        data = np.load(p)
        xs.append(data["x"])
        cs.append(data["c"])
        us.append(data["u"])
        ids.append(cid)
    return xs, cs, us, ids


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-n", "--num-samples", type=int, default=None,
                        help="Number of samples (asked interactively if omitted).")
    parser.add_argument("--name", default=None, help="Run name (default: timestamp).")
    parser.add_argument("--seed", type=int, default=None,
                        help="RNG seed for geometry sampling (default: time-based).")
    parser.add_argument("--nproc", type=int, default=2, help="MAPDL processes.")
    parser.add_argument("--exec-file", default=None,
                        help="Path to the ansys/MAPDL executable (auto-discovered if omitted).")
    parser.add_argument("--run-location", default=None,
                        help="MAPDL working directory (default: PyMAPDL temp).")
    parser.add_argument("--case-timeout", type=float, default=bgd.DEFAULT_CASE_TIMEOUT_SEC,
                        help="Per-case watchdog timeout (s).")
    args = parser.parse_args()

    n = args.num_samples
    if n is None:
        n = int(input("Number of samples to generate: ").strip())
    if n <= 0:
        raise SystemExit("number of samples must be positive")

    seed = args.seed if args.seed is not None else int(time.time())
    name = args.name or time.strftime("run_%Y%m%d_%H%M%S")
    run_dir = HERE / "runs" / name
    parts_dir = run_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== GAOT pipeline: Ansys stage ===")
    print(f"  samples : {n}")
    print(f"  mesh    : {MESH_SIZE} mm  ({N_POINTS} nodes/case)")
    print(f"  plate   : {PLATE.width:g} x {PLATE.height:g} mm")
    print(f"  seed    : {seed}")
    print(f"  out dir : {run_dir}")

    # 1) generate N valid geometries (rejection-sampled so none are lost)
    cases = generate_geometries(n, seed)
    write_geometry_csv(cases, run_dir / "geometry.csv")
    print(f"[1/4] generated {len(cases)} valid ellipse geometries "
          f"-> {run_dir / 'geometry.csv'}")

    # 2+3) mesh at 1.0 mm and solve each in Ansys MAPDL
    launch_args = argparse.Namespace(
        nproc=args.nproc, exec_file=args.exec_file, run_location=args.run_location,
    )
    print(f"[2/4] meshing + solving in Ansys MAPDL ...")
    t0 = time.perf_counter()
    done, failed, reused, timing = solve_all_cases(
        cases, parts_dir, launch_args, args.case_timeout
    )
    wall = time.perf_counter() - t0
    print(f"      solved={done} reused={reused} failed={failed} in {wall:.1f}s")
    print_ansys_timing(timing, done, wall)

    # 4) merge solved cases into a GAOT-format NetCDF
    xs, cs, us, ids = collect_parts(cases, parts_dir)
    if not xs:
        raise SystemExit("no cases solved successfully -- nothing to write")
    nc_path = run_dir / "dataset.nc"
    engine = write_gaot_nc(nc_path, xs, cs, us)
    np.save(run_dir / "case_ids.npy", np.asarray(ids))
    print(f"[3/4] wrote GAOT dataset ({len(ids)} samples, engine={engine}) "
          f"-> {nc_path}")
    u_all = np.stack(us)
    print(f"[4/4] Ansys stress u range: min={u_all.min():.2f} max={u_all.max():.2f} "
          f"MPa (channels sxx,syy,sxy)")
    print()
    print("NEXT: upload this dataset.nc to the cluster and run")
    print(f'      python infer_gaot.py --cases-nc <path>/dataset.nc '
          f'--ckpt .ckpt/time_indep/ellipse.pt')
    print("      to get the trained GAOT model's prediction + error vs Ansys.")


if __name__ == "__main__":
    main()
