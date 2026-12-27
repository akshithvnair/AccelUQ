"""
build_gaot_dataset.py
---------------------
Re-solve the plate-with-hole cases and, for each, sample a fixed number of nodes
and record the fields needed by the GAOT / rigno elasticity operator model:

    x : node coordinates, normalized to [0, 1]          -> shape (P, 2)  (input)
    c : signed distance from each node to the hole       -> shape (P, 1)  (input)
    u : nodal stress components [sxx, syy, sxy] raw MPa  -> shape (P, 3)  (target)

Sampling keeps ALL hole-edge nodes (where the stress concentrates) and fills the
rest with a reproducible random draw from the interior; only nodes with a valid
(nonzero) stress are used, so the quadratic-element midside nodes (which report
zero von Mises) are excluded.

Each case is written to its own ``.npz`` under ``results/gaot_parts/`` so the
run is resumable and can be split across several PBS jobs by case range.  Merge
the per-case files into the final ``Elasticity.nc`` with ``merge_gaot_dataset.py``.

Usage:
    python scripts/build_gaot_dataset.py --start-case 1 --end-case 1600 \
        --exec-file /path/to/ansys241 --run-location /lscratch/$USER/gaot --nproc 2
"""

import argparse
import csv
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ansys.mapdl.core import launch_mapdl
from ansys.mapdl.core.errors import MapdlExitedError

from plate_hole_fea.config import LOADS, MATERIAL, PLATE, RESULTS_DIR, STUDY
from plate_hole_fea.sampling import sample_node_indices, signed_distance_to_ellipse
from plate_hole_fea.solver import solve_static
from plate_hole_fea.workflow import build_model


N_POINTS = 2048       # nodes kept per case (fixed across the dataset)
MESH_SIZE = 1.0       # Kirsch-validated working mesh
STRESS_EPS = 1e-9     # threshold to treat a node's von Mises as "valid" (corner node)

# Per-case watchdog timeout (seconds). PyMAPDL can lose its gRPC connection
# mid-case ("Stream removed / Socket closed"); the error surfaces in a PyMAPDL
# worker thread, so the main thread blocks forever on the dead channel and the
# whole build wedges. If a single case exceeds this budget we treat MAPDL as
# hung, hard-kill it, restart, and count the case as failed so the run keeps
# going. A healthy case at mesh 1.0 finishes well under a minute.
DEFAULT_CASE_TIMEOUT_SEC = 300


class CaseTimeoutError(Exception):
    """Raised when a single case exceeds the watchdog budget (MAPDL hung)."""


def hard_kill_mapdl(mapdl):
    """Forcibly kill the MAPDL OS process without relying on the gRPC channel.

    When MAPDL has hung, mapdl.exit() talks over the same dead channel and can
    itself block, so kill the underlying process directly first. Any worker
    thread still blocked on the connection unblocks once the process is gone.
    """
    for attr in ("_mapdl_process", "_process", "process"):
        proc = getattr(mapdl, attr, None)
        if proc is not None and hasattr(proc, "kill"):
            try:
                proc.kill()
            except Exception:
                pass
    try:
        mapdl.exit(force=True)
    except Exception:
        pass


def build_case_sample_with_timeout(mapdl, case, args, timeout):
    """Run build_case_sample in a worker thread and enforce a wall-clock timeout.

    A thread join is used because a hung PyMAPDL gRPC call cannot be interrupted
    by a signal reliably. If the worker is still alive after ``timeout`` seconds,
    MAPDL is considered hung and CaseTimeoutError is raised; the caller then
    hard-kills and restarts MAPDL.
    """
    box = {"result": None, "error": None}

    def worker():
        try:
            box["result"] = build_case_sample(mapdl, case, args)
        except BaseException as exc:  # noqa: BLE001 - propagate to main thread
            box["error"] = exc

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout)

    if thread.is_alive():
        raise CaseTimeoutError(
            f"case exceeded {timeout}s watchdog budget (MAPDL hung)"
        )
    if box["error"] is not None:
        raise box["error"]
    return box["result"]


# --------------------------------------------------------------------------- #
# MAPDL launch / restart (same options as the rest of the study)              #
# --------------------------------------------------------------------------- #
def launch_mapdl_from_args(args):
    switches = "-smp"
    options = {
        "nproc": args.nproc,
        "additional_switches": switches,
        "start_timeout": 180,
        "license_server_check": False,
        "override": True,
    }
    if args.exec_file:
        options["exec_file"] = args.exec_file
    if args.run_location:
        options["run_location"] = args.run_location
    return launch_mapdl(**options)


def restart_mapdl(mapdl, args):
    try:
        mapdl.exit(force=True)
    except Exception:
        pass
    print("  Restarting MAPDL...")
    return launch_mapdl_from_args(args)


# --------------------------------------------------------------------------- #
# Field extraction and sampling                                               #
# --------------------------------------------------------------------------- #
def extract_full_field(mapdl):
    """Return (node_numbers, x, y, sxx, syy, sxy, von_mises) for all nodes, node-number order.

    sxx, syy, sxy are the in-plane stress components (MPa) and form the target;
    von_mises is extracted only to flag valid corner nodes (quadratic-element
    midside nodes report 0 stress and are dropped downstream).
    """
    mapdl.post1()
    mapdl.set("LAST")
    mapdl.allsel()
    nnum = np.asarray(mapdl.mesh.nnum)
    coords = np.asarray(mapdl.mesh.nodes, dtype=float)
    sxx = np.asarray(mapdl.post_processing.nodal_component_stress("X"), dtype=float)
    syy = np.asarray(mapdl.post_processing.nodal_component_stress("Y"), dtype=float)
    sxy = np.asarray(mapdl.post_processing.nodal_component_stress("XY"), dtype=float)
    von_mises = np.asarray(mapdl.post_processing.nodal_eqv_stress(), dtype=float)
    if not (len(nnum) == coords.shape[0] == len(sxx) == len(syy) == len(sxy) == len(von_mises)):
        raise RuntimeError("misaligned nodal arrays from MAPDL")
    return nnum, coords[:, 0], coords[:, 1], sxx, syy, sxy, von_mises


def hole_boundary_node_numbers(mapdl, geometry):
    """Node numbers lying on the hole edge (exact, via line selection)."""
    mapdl.allsel()
    hole_lines = geometry["hole_lines"]
    mapdl.lsel("S", "LINE", "", hole_lines[0])
    for line_id in hole_lines[1:]:
        mapdl.lsel("A", "LINE", "", line_id)
    mapdl.nsll("S", 1)
    boundary = np.asarray(mapdl.mesh.nnum)
    mapdl.allsel()
    return boundary


def build_case_sample(mapdl, case, args):
    """Solve one case and return (x[P,2], c[P,1], u[P,3]) for GAOT.

    u channels = [sigma_xx, sigma_yy, sigma_xy] in MPa (raw); the GAOT loader
    normalizes each channel from the training split at load time.
    """
    t_mesh = time.perf_counter()
    summary, geometry = build_model(
        mapdl, case, MESH_SIZE, MATERIAL, LOADS, STUDY, return_geometry=True
    )
    mesh_time_sec = time.perf_counter() - t_mesh

    t_solve = time.perf_counter()
    solve_static(mapdl)
    solve_time_sec = time.perf_counter() - t_solve

    nnum, x, y, sxx, syy, sxy, von_mises = extract_full_field(mapdl)
    boundary_nums = hole_boundary_node_numbers(mapdl, geometry)

    # Full mesh node count (all nodes, incl. quadratic midside nodes) before any
    # filtering -- recorded per case so the mesh size can be audited afterwards.
    n_total_nodes = int(nnum.size)

    # Keep only corner nodes (valid, nonzero stress); midside nodes report 0.
    valid = von_mises > STRESS_EPS * (von_mises.max() if von_mises.size else 1.0)
    n_valid_nodes = int(valid.sum())
    nnum, x, y = nnum[valid], x[valid], y[valid]
    sxx, syy, sxy = sxx[valid], syy[valid], sxy[valid]
    is_boundary = np.isin(nnum, boundary_nums)

    if x.size < N_POINTS:
        raise RuntimeError(f"only {x.size} valid nodes (< {N_POINTS})")

    idx = sample_node_indices(is_boundary, n_points=N_POINTS, seed=int(case["case_id"]))

    # Normalize coordinates to [0, 1] to match the GAOT elasticity convention.
    w, h = PLATE.width, PLATE.height
    xn = x[idx] / w
    yn = y[idx] / h
    coords = np.column_stack([xn, yn]).astype(np.float32)  # (P, 2)

    # Signed distance to the hole, in the same normalized units as the coords.
    x0, y0 = float(case["x"]) / w, float(case["y"]) / h
    a, b = float(case["a"]) / w, float(case["b"]) / h
    dist = signed_distance_to_ellipse(coords, (x0, y0), a, b).astype(np.float32)

    # Target: 3 in-plane stress components per node, raw MPa. (von Mises is
    # recoverable from these as sqrt(sxx^2 - sxx*syy + syy^2 + 3*sxy^2).)
    u = np.column_stack([sxx[idx], syy[idx], sxy[idx]]).astype(np.float32)  # (P, 3)
    meta = {
        "n_total_nodes": n_total_nodes,
        "n_valid_nodes": n_valid_nodes,
        "mesh_time_sec": mesh_time_sec,
        "solve_time_sec": solve_time_sec,
    }
    return coords, dist[:, None], u, meta


# --------------------------------------------------------------------------- #
# Driver                                                                       #
# --------------------------------------------------------------------------- #
def iter_cases(dataset_path, start_case, end_case):
    with open(dataset_path, newline="") as source:
        for row in csv.DictReader(source):
            cid = int(row["case_id"])
            if start_case is not None and cid < start_case:
                continue
            if end_case is not None and cid > end_case:
                continue
            yield row


def main():
    parser = argparse.ArgumentParser(description="Build per-case GAOT elasticity samples.")
    parser.add_argument("--dataset", type=Path, default=STUDY.geometry_dataset_path)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "gaot_parts")
    parser.add_argument("--start-case", type=int, default=None)
    parser.add_argument("--end-case", type=int, default=None)
    parser.add_argument("--restart-every", type=int, default=500,
                        help="Restart MAPDL every N cases to free memory.")
    parser.add_argument("--case-timeout", type=float, default=DEFAULT_CASE_TIMEOUT_SEC,
                        help="Per-case watchdog timeout in seconds; if a case "
                        "exceeds this, MAPDL is assumed hung, hard-killed, and "
                        f"restarted (default: {DEFAULT_CASE_TIMEOUT_SEC}).")
    parser.add_argument("--nproc", type=int, default=1)
    parser.add_argument("--exec-file")
    parser.add_argument("--run-location")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    mapdl = launch_mapdl_from_args(args)
    since_restart = 0
    done = failed = skipped = 0
    try:
        for case in iter_cases(args.dataset, args.start_case, args.end_case):
            cid = int(case["case_id"])
            out_path = args.out_dir / f"case_{cid:05d}.npz"
            if out_path.exists():
                skipped += 1
                continue

            if since_restart >= args.restart_every:
                mapdl = restart_mapdl(mapdl, args)
                since_restart = 0

            print(f"case {cid:5d} ({case['shape']}) — solving + sampling")
            try:
                coords, c, u, meta = build_case_sample_with_timeout(
                    mapdl, case, args, args.case_timeout
                )
                np.savez_compressed(
                    out_path, case_id=cid, x=coords, c=c, u=u,
                    n_total_nodes=meta["n_total_nodes"],
                    n_valid_nodes=meta["n_valid_nodes"],
                )
                done += 1
                since_restart += 1
            except CaseTimeoutError as error:
                # MAPDL hung on this case. Hard-kill the (unresponsive) process,
                # restart, count it as failed, and continue so one bad case
                # cannot wedge the whole build.
                print(f"  WATCHDOG on case {cid}: {error!r}")
                hard_kill_mapdl(mapdl)
                mapdl = restart_mapdl(mapdl, args)
                since_restart = 0
                failed += 1
            except MapdlExitedError:
                print(f"  MAPDL crashed on case {cid}; restarting")
                mapdl = restart_mapdl(mapdl, args)
                since_restart = 0
                failed += 1
            except Exception as error:
                print(f"  ERROR on case {cid}: {error!r}")
                # A bad case can corrupt the instance — restart so it doesn't cascade.
                mapdl = restart_mapdl(mapdl, args)
                since_restart = 0
                failed += 1
    finally:
        try:
            mapdl.exit(force=True)
        except Exception:
            pass

    print(f"\nDone. wrote={done} skipped(existing)={skipped} failed={failed}")
    print(f"Per-case files in {args.out_dir}")


if __name__ == "__main__":
    main()
