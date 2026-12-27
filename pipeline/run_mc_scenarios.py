"""
run_mc_scenarios.py -- run the peak-von-Mises Monte Carlo pipeline for a RANGE of
the 20 scenarios defined in mc_scenarios.py. For each scenario i:

  1) write its input-distribution JSON (a,b,x,y mean/std)   -> mc_dists/scnNN.json
  2) Ansys solve M samples        -> montecarlo_run_shakti.py   (runs/scnNN/dataset.nc)
  3) GAOT predict                 -> infer_gaot.py              (runs/scnNN/infer/predictions.npz)
  4) GAOT-vs-Ansys peak-vM hist   -> montecarlo_vm_compare.py   (hist + summary),
     titled with the scenario label and a mu,sigma side box.

Resumable: a scenario whose runs/scnNN/infer/vm_compare_summary.json already
exists is skipped. Run disjoint ranges in separate SLURM jobs for parallelism
(each job starts at most one MAPDL server at a time -> license-safe).

    python run_mc_scenarios.py --scenarios 1-5 -m 1000 \
        --exec-file <ansys241> --nproc 4 --scratch /tmp/mc_$SLURM_JOB_ID --port 50101
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import mc_scenarios as S

HERE = Path(__file__).resolve().parent
PY = sys.executable          # the conda env python running this driver


def parse_range(spec):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return [i for i in out if 1 <= i <= len(S.SCENARIOS)]


def write_dist(i):
    sc = S.SCENARIOS[i - 1]
    d = S.scenario_dist(sc)
    dist_dir = HERE / "mc_dists"
    dist_dir.mkdir(exist_ok=True)
    path = dist_dir / f"scn{i:02d}.json"
    with open(path, "w") as f:
        json.dump({p: {"mean": d[p]["mean"], "std": d[p]["std"]}
                   for p in ("a", "b", "x", "y")}, f, indent=2)
    return path


def run_scenario(i, args):
    sc = S.SCENARIOS[i - 1]
    label = sc[0]
    name = f"scn{i:02d}"
    run_dir = HERE / "runs" / name
    summary = run_dir / "infer" / "vm_compare_summary.json"
    if summary.exists():
        print(f"[skip] {name}: already complete ({summary})", flush=True)
        return
    dist_path = write_dist(i)

    # 1) Ansys mesh+solve of M samples from this scenario's Normals
    subprocess.run(
        [PY, "montecarlo_run_shakti.py", "--dist-file", str(dist_path),
         "-m", str(args.m), "--name", name, "--seed", str(1000 + i),
         "--exec-file", args.exec_file, "--nproc", str(args.nproc),
         "--scratch", args.scratch, "--port", str(args.port)],
        cwd=HERE, check=True)

    # 2) GAOT prediction on the same cases (CPU, same model as the MC)
    subprocess.run(
        [PY, "infer_gaot.py", "--cases-nc", str(run_dir / "dataset.nc"),
         "--device", "cpu", "--out-dir", str(run_dir / "infer")],
        cwd=HERE, check=True)

    # 3) peak-von-Mises histogram GAOT vs Ansys + mu/sigma/KL, titled + box
    subprocess.run(
        [PY, "montecarlo_vm_compare.py", "--infer-dir", str(run_dir / "infer"),
         "--title", f"Scenario {i}: {label}",
         "--dist-file", str(run_dir / "dist_params.json")],
        cwd=HERE, check=True)
    print(f"[done] {name}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", default="1-20", help="e.g. 1-5 or 1,3,5")
    ap.add_argument("-m", "--num-samples", dest="m", type=int, default=1000)
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--exec-file", default=None,
                    help="MAPDL executable (default: pipeline_run_shakti.DEFAULT_EXEC).")
    ap.add_argument("--scratch", default=None)
    ap.add_argument("--port", type=int, default=50098)
    args = ap.parse_args()

    if args.exec_file is None:
        import pipeline_run_shakti as shk
        args.exec_file = shk.DEFAULT_EXEC
    if args.scratch is None:
        args.scratch = f"/tmp/mc_scn_{os.environ.get('SLURM_JOB_ID', 'local')}"

    idxs = parse_range(args.scenarios)
    print(f"running scenarios {idxs}  M={args.m}  port={args.port}  "
          f"scratch={args.scratch}", flush=True)
    for i in idxs:
        t0 = time.perf_counter()
        print(f"\n=== scenario {i}: {S.SCENARIOS[i-1][0]} ===", flush=True)
        try:
            run_scenario(i, args)
        except subprocess.CalledProcessError as e:
            print(f"  [FAIL] scenario {i}: {e}", flush=True)
        print(f"  scenario {i} wall {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
