"""
montecarlo_run_shakti.py -- PARAM Shakti variant of the Monte Carlo Ansys stage.

Same outcome as montecarlo_run.py (build user-specified Normals for a,b,xh,yh ->
draw M valid in-domain samples -> mesh 1.0mm + solve in MAPDL -> GAOT-format
dataset.nc), but it launches MAPDL with the start-gRPC-server-then-connect
pattern from pipeline_run_shakti.py (Shakti compute nodes need LD_LIBRARY_PATH,
which pymapdl's launch_mapdl() scrubs). Run it via montecarlo_shakti.slurm.

    python montecarlo_run_shakti.py --dist-file mc_input_dist.json -m 1000 \
        --name mc1 --exec-file <ansys241> --nproc 4 --scratch /tmp/mc_$JOBID
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "scripts"))

import pipeline_run as base            # noqa: E402  (write helpers)
import pipeline_run_shakti as shk      # noqa: E402  (server-launch solver)
import montecarlo_run as mc            # noqa: E402  (dist + MC sampling)
import build_gaot_dataset as bgd       # noqa: E402
from plate_hole_fea.config import DATASET  # noqa: E402


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dist-file", default=None,
                    help="JSON with {a,b,x,y: {mean,std}} input distributions.")
    for p in mc.PARAMS:
        ap.add_argument(f"--{p}-mean", type=float, default=None)
        ap.add_argument(f"--{p}-std", type=float, default=None)
    ap.add_argument("-m", "--num-samples", type=int, default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--nproc", type=int, default=2)
    ap.add_argument("--exec-file", default=shk.DEFAULT_EXEC)
    ap.add_argument("--scratch", default=None,
                    help="MAPDL run/scratch dir (node-local /tmp recommended)")
    ap.add_argument("--port", type=int, default=50098)
    ap.add_argument("--case-timeout", type=float, default=bgd.DEFAULT_CASE_TIMEOUT_SEC)
    args = ap.parse_args()

    dist = mc.load_dist(args)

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
    scratch = args.scratch or f"/tmp/mc_pipe_{os.environ.get('SLURM_JOB_ID', 'local')}"

    with open(run_dir / "dist_params.json", "w") as f:
        json.dump({"source": "user-specified", "params": dist}, f, indent=2)

    print("=== Monte Carlo (PARAM Shakti): user Normals + Ansys solve ===")
    print(f"  MC draws: {m}")
    print(f"  mesh    : {base.MESH_SIZE} mm ({base.N_POINTS} nodes/case)")
    print(f"  seed    : {seed}")
    print(f"  out dir : {run_dir}")
    print(f"  scratch : {scratch}")
    for p in mc.PARAMS:
        label = {"x": "xh", "y": "yh"}.get(p, p)
        lo, hi = mc.DOMAIN[p]
        print(f"    {label:>2} ~ N(mean={dist[p]['mean']:.4f}, std={dist[p]['std']:.4f})"
              f"   domain [{lo:g}, {hi:g}]")

    # draw M valid in-domain MC samples (rejection-sampled)
    cases = mc.draw_mc_samples(dist, m, seed, DATASET.max_attempts_per_case)
    base.write_geometry_csv(cases, run_dir / "mc_geometry.csv")
    print(f"[1/3] drew {len(cases)} valid in-domain Monte Carlo geometries "
          f"-> {run_dir / 'mc_geometry.csv'}")

    print("[2/3] meshing + solving via MAPDL gRPC server ...")
    t0 = time.perf_counter()
    done, failed, reused, timing = shk.solve_all_cases_server(
        cases, parts_dir, args.exec_file, args.nproc, scratch, args.port,
        args.case_timeout)
    wall = time.perf_counter() - t0
    print(f"      solved={done} reused={reused} failed={failed} in {wall:.1f}s")
    base.print_ansys_timing(timing, done, wall)

    xs, cs, us, ids = base.collect_parts(cases, parts_dir)
    if not xs:
        raise SystemExit("no cases solved successfully -- nothing to write")
    nc_path = run_dir / "dataset.nc"
    engine = base.write_gaot_nc(nc_path, xs, cs, us)
    np.save(run_dir / "case_ids.npy", np.asarray(ids))
    u_all = np.stack(us)
    print(f"[3/3] wrote GAOT dataset ({len(ids)} samples, engine={engine}) -> {nc_path}")
    print(f"      Ansys stress u range: min={u_all.min():.2f} max={u_all.max():.2f} MPa")
    print()
    print("NEXT (same cluster): GAOT inference on this dataset.nc")
    print(f"      python infer_gaot.py --cases-nc runs/{name}/dataset.nc \\")
    print( "          --ckpt .ckpt/time_indep/ellipse.pt --device cpu \\")
    print(f"          --out-dir runs/{name}/infer")
    print("THEN: python montecarlo_vm_compare.py --infer-dir "
          f"runs/{name}/infer")


if __name__ == "__main__":
    main()
