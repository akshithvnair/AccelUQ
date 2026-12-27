"""
pipeline_run_shakti.py -- PARAM Shakti variant of the Ansys pipeline stage.

Identical outcome to pipeline_run.py (generate N random valid ellipses ->
mesh 1.0 mm + solve in MAPDL -> GAOT-format dataset.nc), but it launches MAPDL
with the **start-gRPC-server-then-connect** pattern instead of pymapdl's
launch_mapdl().

Why: on PARAM Shakti the compute nodes lack MAPDL's system libraries, so the
job must set LD_LIBRARY_PATH (Ansys-bundled legacy libs + a conda X11/Mesa env);
but pymapdl's launch_mapdl() SCRUBS LD_LIBRARY_PATH when it spawns MAPDL, so
MAPDL dies. Starting the MAPDL gRPC server ourselves (which inherits the job's
full LD_LIBRARY_PATH) and connecting a pymapdl client to it avoids that.

Run it via gaot_pipeline_shakti.slurm (which sets the env). One MAPDL server is
started per job and reused across all cases; it is restarted on a hang/crash.
"""

import argparse
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "scripts"))

import pipeline_run as base          # noqa: E402  (reuse generate/merge helpers)
import build_gaot_dataset as bgd     # noqa: E402  (build_case_sample_with_timeout, ...)

DEFAULT_EXEC = "/home/apps/iitms/ansys2024r1/ansys_inc/v241/ansys/bin/ansys241"


def start_mapdl_server(exec_file, nproc, run_location, port, start_timeout=300):
    """Start `ansys241 -grpc` ourselves (inherits our LD_LIBRARY_PATH) and return
    a connected pymapdl Mapdl plus the server subprocess."""
    os.makedirs(run_location, exist_ok=True)
    log = open(os.path.join(run_location, "mapdl_srv.log"), "a")
    proc = subprocess.Popen(
        [exec_file, "-grpc", "-port", str(port), "-smp", "-np", str(nproc), "-j", "file"],
        cwd=run_location, stdout=log, stderr=subprocess.STDOUT,
    )
    deadline = time.time() + start_timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"MAPDL server exited early (see {run_location}/mapdl_srv.log)")
        s = socket.socket()
        try:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                break
        finally:
            s.close()
        time.sleep(1)
    else:
        raise RuntimeError("MAPDL server did not start listening in time")

    from ansys.mapdl.core import Mapdl
    mapdl = Mapdl(ip="127.0.0.1", port=port, cleanup_on_exit=False)
    return mapdl, proc


def stop_mapdl_server(mapdl, proc):
    try:
        mapdl.exit()
    except Exception:
        pass
    if proc is not None:
        try:
            proc.terminate()
            proc.wait(timeout=15)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def restart_mapdl_server(old_mapdl, old_proc, exec_file, nproc, run_location, port,
                         attempts=6, base_wait=5.0):
    """Stop the current MAPDL server and bring up a fresh one, RETRYING on a
    failed relaunch. After a crash the old process can still hold `port` for a
    few seconds, and the shared license server may briefly refuse a checkout, so
    a single start attempt is not reliable. Returns (mapdl, proc); raises only if
    every attempt fails."""
    stop_mapdl_server(old_mapdl, old_proc)
    last = None
    for i in range(1, attempts + 1):
        wait = base_wait * i          # linear backoff: 5,10,15,... let port + license free up
        time.sleep(wait)
        try:
            return start_mapdl_server(exec_file, nproc, run_location, port)
        except Exception as error:
            last = error
            print(f"    restart attempt {i}/{attempts} failed: {error!r} "
                  f"(retrying in {base_wait * (i + 1):.0f}s)", flush=True)
    raise RuntimeError(f"MAPDL server could not be restarted after {attempts} "
                       f"attempts; last error: {last!r}")


def solve_all_cases_server(cases, parts_dir, exec_file, nproc, scratch, port,
                           case_timeout, restart_every=200):
    """Mesh+solve every case against one MAPDL gRPC server, restarting it on a
    hang/crash. Reuses build_gaot_dataset.build_case_sample (needs a connected
    mapdl). Per-case .npz are written so the run is resumable."""
    dummy = argparse.Namespace(nproc=nproc, exec_file=exec_file, run_location=scratch)
    mapdl, proc = start_mapdl_server(exec_file, nproc, scratch, port)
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
                mapdl, proc = restart_mapdl_server(
                    mapdl, proc, exec_file, nproc, scratch, port)
                since_restart = 0
            print(f"  case {cid:5d} (a={case['a']:.2f} b={case['b']:.2f} "
                  f"x={case['x']:.2f} y={case['y']:.2f}) -- solving", flush=True)
            try:
                coords, c, u, meta = bgd.build_case_sample_with_timeout(
                    mapdl, case, dummy, case_timeout)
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
                print(f"    WATCHDOG case {cid}: {error!r}; restarting server")
                mapdl, proc = restart_mapdl_server(
                    mapdl, proc, exec_file, nproc, scratch, port)
                since_restart = 0
                failed += 1
            except Exception as error:
                print(f"    ERROR case {cid}: {error!r}; restarting server")
                mapdl, proc = restart_mapdl_server(
                    mapdl, proc, exec_file, nproc, scratch, port)
                since_restart = 0
                failed += 1
    finally:
        stop_mapdl_server(mapdl, proc)
    timing = {"mesh_total_sec": mesh_total, "solve_total_sec": solve_total}
    return done, failed, reused, timing


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-n", "--num-samples", type=int, default=None)
    parser.add_argument("--name", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--nproc", type=int, default=2)
    parser.add_argument("--exec-file", default=DEFAULT_EXEC)
    parser.add_argument("--scratch", default=None,
                        help="MAPDL run/scratch dir (node-local /tmp recommended)")
    parser.add_argument("--port", type=int, default=50098)
    parser.add_argument("--case-timeout", type=float, default=bgd.DEFAULT_CASE_TIMEOUT_SEC)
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
    scratch = args.scratch or f"/tmp/mapdl_pipe_{os.environ.get('SLURM_JOB_ID', 'local')}"

    print("=== GAOT pipeline (PARAM Shakti): Ansys stage ===")
    print(f"  samples : {n}")
    print(f"  mesh    : {base.MESH_SIZE} mm ({base.N_POINTS} nodes/case)")
    print(f"  seed    : {seed}")
    print(f"  out dir : {run_dir}")
    print(f"  scratch : {scratch}")
    print(f"  exec    : {args.exec_file}")

    cases = base.generate_geometries(n, seed)
    base.write_geometry_csv(cases, run_dir / "geometry.csv")
    print(f"[1/3] generated {len(cases)} valid ellipse geometries "
          f"-> {run_dir / 'geometry.csv'}")

    print("[2/3] meshing + solving via MAPDL gRPC server ...")
    t0 = time.perf_counter()
    done, failed, reused, timing = solve_all_cases_server(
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
    print(f"[3/3] wrote GAOT dataset ({len(ids)} samples, engine={engine}) "
          f"-> {nc_path}")
    print(f"      Ansys stress u range: min={u_all.min():.2f} "
          f"max={u_all.max():.2f} MPa")
    print()
    print("NEXT: run infer_gaot.py (same cluster) to get the trained GAOT")
    print(f"      model's prediction + error vs Ansys for {nc_path}")


if __name__ == "__main__":
    main()
