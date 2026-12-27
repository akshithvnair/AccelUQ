"""
montecarlo_run.py -- LOCAL Ansys stage of the Monte Carlo uncertainty study.

*** INPUT DISTRIBUTIONS ARE USER-SPECIFIED (mean + std per parameter). ***

You provide a mean and std for each geometry parameter a, b, xh, yh (via a small
JSON file, --dist-file, or CLI flags). This script then:

  1. Builds an independent Normal(mean, std) for each of a, b, x, y from YOUR
     numbers -- nothing is fitted from a prior run.
  2. DRAWS M Monte Carlo samples. Each draw is kept only if it is valid:
       (a) every parameter lands INSIDE its own domain
           a, b in DATASET.semi_axis_range (default 1.0 .. 12.5)
           x, y in DATASET.center_range    (default 10.0 .. 40.0)
       (b) the whole ellipse passes validate_geometry() -- fully inside the
           50x50 plate with the configured edge clearance.
     Draws that fall outside the domain or fail validity are discarded and
     redrawn (rejection sampling = a truncated Normal), so exactly M valid
     samples are produced. Mass outside the domain is simply not used.
  3. Meshes + solves each of the M samples in Ansys MAPDL at MESH_SIZE = 1.0 mm
     (the mesh the trained GAOT model was built on), sampling 2048 nodes/case.
  4. Writes a GAOT-format `dataset.nc` (x, c, u=[sxx,syy,sxy] from Ansys) plus
     per-case .npz, and records the input distributions (`dist_params.json`) and
     the drawn samples (`mc_geometry.csv`).

Then run infer_gaot.py (GAOT predicts u, stored alongside the Ansys u) and
montecarlo_vm_compare.py (peak-von-Mises distribution: GAOT vs Ansys + KL).

Input distribution file (JSON), e.g. mc_input_dist.json:
    {
      "a": {"mean": 6.5, "std": 3.0},
      "b": {"mean": 6.5, "std": 3.0},
      "x": {"mean": 25.0, "std": 8.0},
      "y": {"mean": 25.0, "std": 8.0}
    }

Usage:
    python montecarlo_run.py --dist-file mc_input_dist.json -m 1000 --name mc1
    python montecarlo_run.py --a-mean 6.5 --a-std 3 --b-mean 6.5 --b-std 3 \
        --x-mean 25 --x-std 8 --y-mean 25 --y-std 8 -m 1000
"""

import argparse
import csv
import json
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
import build_gaot_dataset as bgd  # noqa: E402

# reuse the solve/collect/write helpers from the pipeline's Ansys stage
import pipeline_run as pr  # noqa: E402

MESH_SIZE = bgd.MESH_SIZE   # 1.0 mm -- matches the trained GAOT model
N_POINTS = bgd.N_POINTS     # 2048 nodes per case

PARAMS = ("a", "b", "x", "y")   # x = xh (hole center x), y = yh (hole center y)

# per-parameter valid domain (the Normal is truncated to this at sampling time)
_AXIS_MIN, _AXIS_MAX = DATASET.semi_axis_range      # a, b
_CENTER_MIN, _CENTER_MAX = DATASET.center_range     # x, y
DOMAIN = {
    "a": (_AXIS_MIN, _AXIS_MAX),
    "b": (_AXIS_MIN, _AXIS_MAX),
    "x": (_CENTER_MIN, _CENTER_MAX),
    "y": (_CENTER_MIN, _CENTER_MAX),
}


def load_dist(args):
    """Build {param: {mean, std}} from --dist-file and/or CLI flags.

    CLI flags override the file. Every parameter must end up with a mean and std."""
    dist = {p: {} for p in PARAMS}
    if args.dist_file:
        with open(args.dist_file) as f:
            data = json.load(f)
        for p in PARAMS:
            if p not in data:
                raise SystemExit(f"dist-file missing parameter '{p}'")
            dist[p]["mean"] = float(data[p]["mean"])
            dist[p]["std"] = float(data[p]["std"])
    # CLI overrides / fills
    cli = {
        "a": (args.a_mean, args.a_std), "b": (args.b_mean, args.b_std),
        "x": (args.x_mean, args.x_std), "y": (args.y_mean, args.y_std),
    }
    for p, (mean, std) in cli.items():
        if mean is not None:
            dist[p]["mean"] = float(mean)
        if std is not None:
            dist[p]["std"] = float(std)
    for p in PARAMS:
        if "mean" not in dist[p] or "std" not in dist[p]:
            raise SystemExit(
                f"no mean/std for '{p}'. Provide --dist-file or the --{p}-mean/"
                f"--{p}-std flags.")
        if dist[p]["std"] < 0:
            raise SystemExit(f"std for '{p}' must be >= 0")
        lo, hi = DOMAIN[p]
        dist[p]["domain"] = [lo, hi]
    return dist


def sample_mc_case(rng, dist, case_id, max_attempts):
    """Draw one candidate from the user Normals; keep only if every parameter is
    inside its domain AND the whole ellipse is a valid geometry."""
    for _ in range(max_attempts):
        vals = {p: rng.gauss(dist[p]["mean"], dist[p]["std"]) for p in PARAMS}
        # (a) per-parameter domain (truncate the Normal to the domain)
        if any(not (DOMAIN[p][0] <= vals[p] <= DOMAIN[p][1]) for p in PARAMS):
            continue
        case = {
            "case_id": int(case_id), "width": PLATE.width, "height": PLATE.height,
            "a": vals["a"], "b": vals["b"], "x": vals["x"], "y": vals["y"],
            "shape": "ellipse",
        }
        # (b) full geometry validity (fits plate with clearance)
        try:
            validate_geometry(case)
            return case
        except ValueError:
            continue
    raise RuntimeError(
        f"could not draw a valid in-domain sample for case {case_id} in "
        f"{max_attempts} attempts -- the given Normals may put most mass outside "
        f"the valid domain")


def draw_mc_samples(dist, m, seed, max_attempts):
    rng = random.Random(seed)
    return [sample_mc_case(rng, dist, i + 1, max_attempts) for i in range(m)]


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dist-file", default=None,
                    help="JSON with {a,b,x,y: {mean,std}} input distributions.")
    for p in PARAMS:
        ap.add_argument(f"--{p}-mean", type=float, default=None,
                        help=f"mean of the Normal for {p} (overrides dist-file).")
        ap.add_argument(f"--{p}-std", type=float, default=None,
                        help=f"std of the Normal for {p} (overrides dist-file).")
    ap.add_argument("-m", "--num-samples", type=int, default=None,
                    help="Number of Monte Carlo samples (asked interactively if omitted).")
    ap.add_argument("--name", default=None, help="MC run name (default: mc_<timestamp>).")
    ap.add_argument("--seed", type=int, default=None,
                    help="RNG seed for Monte Carlo sampling (default: time-based).")
    ap.add_argument("--nproc", type=int, default=2, help="MAPDL processes.")
    ap.add_argument("--exec-file", default=None,
                    help="Path to the ansys/MAPDL executable (auto-discovered if omitted).")
    ap.add_argument("--run-location", default=None,
                    help="MAPDL working directory (default: PyMAPDL temp).")
    ap.add_argument("--case-timeout", type=float, default=bgd.DEFAULT_CASE_TIMEOUT_SEC,
                    help="Per-case watchdog timeout (s).")
    args = ap.parse_args()

    dist = load_dist(args)

    m = args.num_samples
    if m is None:
        m = int(input("Number of Monte Carlo samples to draw: ").strip())
    if m <= 0:
        raise SystemExit("number of samples must be positive")

    seed = args.seed if args.seed is not None else int(time.time())
    name = args.name or time.strftime("mc_%Y%m%d_%H%M%S")
    run_dir = HERE / "runs" / name
    parts_dir = run_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    with open(run_dir / "dist_params.json", "w") as f:
        json.dump({"source": "user-specified", "params": dist}, f, indent=2)

    print("=== Monte Carlo stage: user-specified Normals + Ansys solve ===")
    print(f"  MC draws: {m}")
    print(f"  mesh    : {MESH_SIZE} mm  ({N_POINTS} nodes/case)")
    print(f"  seed    : {seed}")
    print(f"  out dir : {run_dir}")
    print("  input Normal(mean, std) per parameter [truncated to domain]:")
    for p in PARAMS:
        label = {"x": "xh", "y": "yh"}.get(p, p)
        lo, hi = DOMAIN[p]
        print(f"    {label:>2} ~ N(mean={dist[p]['mean']:.4f}, std={dist[p]['std']:.4f})"
              f"   domain [{lo:g}, {hi:g}]")

    # draw M valid, in-domain Monte Carlo samples (rejection-sampled)
    cases = draw_mc_samples(dist, m, seed, DATASET.max_attempts_per_case)
    pr.write_geometry_csv(cases, run_dir / "mc_geometry.csv")
    print(f"[1/4] drew {len(cases)} valid in-domain Monte Carlo geometries "
          f"-> {run_dir / 'mc_geometry.csv'}")

    # mesh at 1.0 mm and solve each in Ansys MAPDL (reuse pipeline solver)
    launch_args = argparse.Namespace(
        nproc=args.nproc, exec_file=args.exec_file, run_location=args.run_location,
    )
    print("[2/4] meshing + solving in Ansys MAPDL ...")
    t0 = time.perf_counter()
    done, failed, reused, timing = pr.solve_all_cases(
        cases, parts_dir, launch_args, args.case_timeout)
    wall = time.perf_counter() - t0
    print(f"      solved={done} reused={reused} failed={failed} in {wall:.1f}s")
    pr.print_ansys_timing(timing, done, wall)

    # merge into a GAOT-format NetCDF
    xs, cs, us, ids = pr.collect_parts(cases, parts_dir)
    if not xs:
        raise SystemExit("no cases solved successfully -- nothing to write")
    nc_path = run_dir / "dataset.nc"
    engine = pr.write_gaot_nc(nc_path, xs, cs, us)
    np.save(run_dir / "case_ids.npy", np.asarray(ids))
    print(f"[3/4] wrote GAOT dataset ({len(ids)} samples, engine={engine}) -> {nc_path}")
    u_all = np.stack(us)
    print(f"[4/4] Ansys stress u range: min={u_all.min():.2f} max={u_all.max():.2f} MPa")
    print()
    print("NEXT (on the cluster): run GAOT inference on this dataset.nc")
    print(f'      python infer_gaot.py --cases-nc runs/{name}/dataset.nc \\')
    print( '          --ckpt .ckpt/time_indep/ellipse.pt --device cpu \\')
    print(f'          --out-dir runs/{name}/infer')
    print("THEN: python montecarlo_vm_compare.py --infer-dir "
          f"runs/{name}/infer")


if __name__ == "__main__":
    main()
