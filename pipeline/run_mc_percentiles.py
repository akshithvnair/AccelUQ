"""
run_mc_percentiles.py -- Task 2: peak-von-Mises Monte Carlo on PERCENTILES of the
per-case test-set L2 error (instead of the 20 hand-picked scenarios).

The base geometries come from pick_percentile_cases.py (repo root), which writes
  pipeline/percentile_cases.csv  and  pipeline/mc_dists/pctNNN.json
for each requested percentile p (0 = best case, 100 = worst case). Each JSON holds
Normal(mean, std) for a, b, xh, yh, with the mean = that percentile case's geometry
and each std a fixed small % of its mean.

For each percentile this driver runs, in two selectable stages:
  stage "ansys" (CPU + Ansys license, 'small' partition):
      montecarlo_run_shakti.py  -> draw M valid samples, mesh+solve -> runs/pctNNN/dataset.nc
  stage "gaot" (GPU, 'sgpu' partition):
      infer_gaot.py --device cuda:0  -> GAOT prediction on the SAME cases (TIMED on GPU)
      montecarlo_vm_compare.py       -> GAOT-vs-Ansys peak-vM Normal overlay, titled with
                                        the percentile and the base-case L2 error.

Splitting the stages keeps the long Ansys solve on CPU nodes and the fast GAOT
prediction on a GPU node (where its per-case time is measured -- Task 3).

Resumable: a percentile whose stage output already exists is skipped.

    # CPU job(s):  python run_mc_percentiles.py --stage ansys --percentiles 0,20,25 -m 1000 ...
    # GPU job:     python run_mc_percentiles.py --stage gaot  --percentiles all   --device cuda:0
"""

import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
CASES_CSV = HERE / "percentile_cases.csv"
DIST_DIR = HERE / "mc_dists"


def load_cases():
    if not CASES_CSV.exists():
        raise SystemExit(f"missing {CASES_CSV}; run pick_percentile_cases.py first.")
    with open(CASES_CSV) as f:
        return list(csv.DictReader(f))


def select(cases, spec):
    if spec in (None, "all", ""):
        return cases
    want = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-"); want |= set(range(int(a), int(b) + 1))
        elif part:
            want.add(int(part))
    return [c for c in cases if int(c["percentile"]) in want]


def run_ansys(case, args):
    p = int(case["percentile"])
    name = f"pct{p:03d}"
    dist_path = DIST_DIR / f"{name}.json"
    run_dir = HERE / "runs" / name
    if (run_dir / "dataset.nc").exists():
        print(f"[skip] {name}: dataset.nc already present", flush=True)
        return
    if not dist_path.exists():
        raise SystemExit(f"missing {dist_path}; run pick_percentile_cases.py first.")
    subprocess.run(
        [PY, "montecarlo_run_shakti.py", "--dist-file", str(dist_path),
         "-m", str(args.m), "--name", name, "--seed", str(2000 + p),
         "--exec-file", args.exec_file, "--nproc", str(args.nproc),
         "--scratch", args.scratch, "--port", str(args.port)],
        cwd=HERE, check=True)


def run_gaot(case, args):
    p = int(case["percentile"])
    name = f"pct{p:03d}"
    run_dir = HERE / "runs" / name
    infer_dir = run_dir / "infer"
    l2 = float(case["rel_l2_percent"])
    if not (run_dir / "dataset.nc").exists():
        print(f"[warn] {name}: no dataset.nc yet (run the ansys stage first); skipping",
              flush=True)
        return
    if (infer_dir / "vm_compare_summary.json").exists():
        print(f"[skip] {name}: GAOT compare already done", flush=True)
        return
    # GAOT prediction on GPU (infer_gaot.py times the forward pass and writes timing.json)
    subprocess.run(
        [PY, "infer_gaot.py", "--cases-nc", str(run_dir / "dataset.nc"),
         "--device", args.device, "--out-dir", str(infer_dir)],
        cwd=HERE, check=True)
    # GAOT-vs-Ansys peak-vM Normal overlay, annotated with percentile + base L2 error
    subprocess.run(
        [PY, "montecarlo_vm_compare.py", "--infer-dir", str(infer_dir),
         "--title", f"L2 percentile {p} (base-case field L2 = {l2:.3f}%)",
         "--dist-file", str(run_dir / "dist_params.json"),
         "--l2-error", f"{l2:.4f}", "--percentile", str(p)],
        cwd=HERE, check=True)
    print(f"[done] {name}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["ansys", "gaot", "both"], default="both")
    ap.add_argument("--percentiles", default="all", help="e.g. all | 0,20,25 | 0-50")
    ap.add_argument("-m", "--num-samples", dest="m", type=int, default=1000)
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--exec-file", default=None,
                    help="MAPDL executable (default: pipeline_run_shakti.DEFAULT_EXEC).")
    ap.add_argument("--scratch", default=None)
    ap.add_argument("--port", type=int, default=50099)
    ap.add_argument("--device", default="cuda:0", help="GAOT device for the gaot stage.")
    args = ap.parse_args()

    if args.exec_file is None:
        import pipeline_run_shakti as shk
        args.exec_file = shk.DEFAULT_EXEC
    if args.scratch is None:
        args.scratch = f"/tmp/mc_pct_{os.environ.get('SLURM_JOB_ID', 'local')}"

    cases = select(load_cases(), args.percentiles)
    pcts = [int(c["percentile"]) for c in cases]
    print(f"stage={args.stage}  percentiles={pcts}  M={args.m}  device={args.device}",
          flush=True)

    for case in cases:
        p = int(case["percentile"])
        t0 = time.perf_counter()
        print(f"\n=== percentile {p}  (L2={case['rel_l2_percent']}%  "
              f"a={case['a']} b={case['b']} xh={case['xh']} yh={case['yh']}) ===",
              flush=True)
        try:
            if args.stage in ("ansys", "both"):
                run_ansys(case, args)
            if args.stage in ("gaot", "both"):
                run_gaot(case, args)
        except subprocess.CalledProcessError as e:
            print(f"  [FAIL] percentile {p}: {e}", flush=True)
        print(f"  percentile {p} wall {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
