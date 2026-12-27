"""
kirsch_convergence.py
---------------------
Mesh-convergence study for the single Kirsch-appropriate case (a small circular
hole near the plate centre), comparing the finite-element solution against the
*full-field* Kirsch analytical solution.

For every mesh size this module:

  1. Solves the case (same build/solve pipeline as the whole study).
  2. Reads the FE nodal displacement and von Mises stress at *every* node.
  3. Evaluates the Kirsch analytical displacement and von Mises stress at those
     same node locations (see plate_hole_fea.kirsch).
  4. Computes, for displacement and stress, the RMS "L2" norm of
        - the FE field,
        - the analytical field,
        - the FE-minus-analytical error,
     using the exact same RMS-over-nodes definition as postprocessing.py, so the
     numbers are directly comparable to the rest of the study.
  5. Writes a deformed-mesh picture (nodes displaced, coloured by displacement
     magnitude) so the mesh can be inspected at each refinement level.

The analytical displacement is tied to the hole centre, whereas the FE
displacement is tied to the model's supports; the two differ by a rigid-body
translation, which is removed by mean-matching before any displacement norm or
error is computed.  Stress needs no such correction.

The plate is finite while Kirsch assumes an infinite plate, so the error does
not vanish at the finest mesh: it converges to a small finite-size floor.  That
floor is itself a useful, physically meaningful result.
"""

import csv

import matplotlib

matplotlib.use("Agg")  # headless backend (cluster, no display)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

from . import kirsch
from .postprocessing import normalized_l2_norm
from .solver import solve_static
from .workflow import build_model


KIRSCH_CONVERGENCE_FIELDS = [
    "case_id",
    "x",
    "y",
    "radius",
    "mesh_size",
    "hole_edge_size",
    "node_count",
    "element_count",
    # displacement (mm)
    "fe_displacement_l2",
    "analytical_displacement_l2",
    "displacement_error_l2",
    "displacement_error_percent",
    # stress (MPa)
    "fe_stress_l2",
    "analytical_stress_l2",
    "stress_error_l2",
    "stress_error_percent",
    # peak values for reference
    "fe_max_von_mises",
    "analytical_max_von_mises",
    "solve_time_sec",
    "status",
]


# Corner-node count per VTK cell type (quadratic elements list their corner
# nodes first, so we only need the leading entries to draw the element outline).
_VTK_CORNERS = {
    5: 3,   # VTK_TRIANGLE
    9: 4,   # VTK_QUAD
    22: 3,  # VTK_QUADRATIC_TRIANGLE
    23: 4,  # VTK_QUADRATIC_QUAD
    28: 4,  # VTK_BIQUADRATIC_QUAD (9-node)
}


# --------------------------------------------------------------------------- #
# Field extraction and evaluation                                             #
# --------------------------------------------------------------------------- #
def extract_fe_nodal_fields(mapdl):
    """Return the FE node coordinates and result fields as aligned arrays."""
    mapdl.post1()
    mapdl.set("LAST")
    mapdl.allsel()

    coords = np.asarray(mapdl.mesh.nodes, dtype=float)  # (N, 3), node-number order
    node_x = coords[:, 0]
    node_y = coords[:, 1]

    ux = np.asarray(mapdl.post_processing.nodal_displacement("X"), dtype=float)
    uy = np.asarray(mapdl.post_processing.nodal_displacement("Y"), dtype=float)
    von_mises = np.asarray(mapdl.post_processing.nodal_eqv_stress(), dtype=float)

    n = len(node_x)
    if not (len(ux) == len(uy) == len(von_mises) == n):
        raise RuntimeError(
            "FE nodal arrays are misaligned "
            f"(coords {n}, ux {len(ux)}, uy {len(uy)}, vm {len(von_mises)})."
        )

    return {
        "x": node_x,
        "y": node_y,
        "ux": ux,
        "uy": uy,
        "disp_mag": np.hypot(ux, uy),
        "von_mises": von_mises,
    }


def analytical_nodal_fields(fe, case, material, loads):
    """
    Evaluate the Kirsch analytical displacement and von Mises stress at the FE
    node locations.  The analytical displacement is re-anchored to the FE frame
    by removing the best-fit rigid-body translation.

    ``fe`` is the dict returned by :func:`extract_fe_nodal_fields`.
    """
    sigma = loads.remote_stress
    a = float(case["radius"])
    x0 = float(case["x"])
    y0 = float(case["y"])

    # Node positions relative to the hole centre.
    rel_x = fe["x"] - x0
    rel_y = fe["y"] - y0

    ux_a = np.empty_like(rel_x)
    uy_a = np.empty_like(rel_y)
    vm_a = np.empty_like(rel_x)
    for i in range(rel_x.size):
        uxi, uyi = kirsch.displacement_field(
            sigma, a, rel_x[i], rel_y[i], material.youngs_modulus, material.poisson_ratio
        )
        ux_a[i] = uxi
        uy_a[i] = uyi
        r = float(np.hypot(rel_x[i], rel_y[i]))
        theta = float(np.arctan2(rel_y[i], rel_x[i]))
        vm_a[i] = kirsch.von_mises_field(sigma, a, max(r, a), theta)

    # Remove the rigid-body translation between the analytical (hole-centre
    # anchored) and FE (support anchored) displacement references.
    tx = float(np.mean(fe["ux"] - ux_a))
    ty = float(np.mean(fe["uy"] - uy_a))
    ux_a += tx
    uy_a += ty

    return {
        "ux": ux_a,
        "uy": uy_a,
        "disp_mag": np.hypot(ux_a, uy_a),
        "von_mises": vm_a,
    }


# --------------------------------------------------------------------------- #
# Norms                                                                        #
# --------------------------------------------------------------------------- #
def compute_norm_row(case, mesh_summary, fe, analytical, solve_time):
    """Assemble one CSV row of FE / analytical / error L2 norms."""
    # Displacement is a primary DOF, valid at every node (corner and midside),
    # so its norms use the full node set.
    disp_err = np.hypot(fe["ux"] - analytical["ux"], fe["uy"] - analytical["uy"])
    fe_disp_l2 = normalized_l2_norm(fe["disp_mag"])
    an_disp_l2 = normalized_l2_norm(analytical["disp_mag"])
    disp_err_l2 = normalized_l2_norm(disp_err)

    # Stress is only meaningful where the FE solver reports it.  PLANE183 is a
    # quadratic (8-node) element, and nodal_eqv_stress() returns 0 at the
    # midside nodes (~3/4 of all nodes), which would halve the FE stress RMS and
    # make it incomparable with the (full-field) analytical value.  Compare FE
    # and analytical stress on the same valid node set: those with nonzero FE
    # von Mises (i.e. the corner nodes that actually carry a stress result).
    fe_vm = fe["von_mises"]
    an_vm = analytical["von_mises"]
    peak = float(np.max(fe_vm)) if fe_vm.size else 0.0
    stress_mask = fe_vm > 1e-9 * peak if peak > 0 else np.ones_like(fe_vm, dtype=bool)
    fe_vm_valid = fe_vm[stress_mask]
    an_vm_valid = an_vm[stress_mask]
    stress_err = np.abs(fe_vm_valid - an_vm_valid)

    fe_stress_l2 = normalized_l2_norm(fe_vm_valid)
    an_stress_l2 = normalized_l2_norm(an_vm_valid)
    stress_err_l2 = normalized_l2_norm(stress_err)

    return {
        "case_id": int(case["case_id"]),
        "x": float(case["x"]),
        "y": float(case["y"]),
        "radius": float(case["radius"]),
        "mesh_size": float(mesh_summary["mesh_size"]),
        "hole_edge_size": float(mesh_summary["hole_edge_size"]),
        "node_count": int(mesh_summary["node_count"]),
        "element_count": int(mesh_summary["element_count"]),
        "fe_displacement_l2": fe_disp_l2,
        "analytical_displacement_l2": an_disp_l2,
        "displacement_error_l2": disp_err_l2,
        "displacement_error_percent": disp_err_l2 / an_disp_l2 * 100.0 if an_disp_l2 else float("nan"),
        "fe_stress_l2": fe_stress_l2,
        "analytical_stress_l2": an_stress_l2,
        "stress_error_l2": stress_err_l2,
        "stress_error_percent": stress_err_l2 / an_stress_l2 * 100.0 if an_stress_l2 else float("nan"),
        "fe_max_von_mises": float(np.max(fe["von_mises"])),
        "analytical_max_von_mises": float(np.max(analytical["von_mises"])),
        "solve_time_sec": float(solve_time),
        "status": "completed",
    }


# --------------------------------------------------------------------------- #
# Deformed-mesh picture (Task 2)                                              #
# --------------------------------------------------------------------------- #
def save_deformed_mesh_figure(mapdl, fe, case, mesh_size, out_path):
    """
    Draw the (scaled) deformed mesh, coloured by displacement magnitude, using
    the element connectivity from the PyVista grid.  Pure data extraction plus
    a matplotlib Agg render, so it works headless on the cluster.
    """
    grid = mapdl.mesh.grid
    points = np.asarray(grid.points, dtype=float)
    disp = np.column_stack([fe["ux"], fe["uy"]])

    if points.shape[0] != disp.shape[0]:
        # Grid/point ordering mismatch — skip rather than draw something wrong.
        raise RuntimeError(
            f"grid points ({points.shape[0]}) != nodes ({disp.shape[0]}); skipping mesh plot"
        )

    max_disp = float(np.max(fe["disp_mag"])) or 1.0
    plate_size = max(float(case.get("width", 50.0)), float(case.get("height", 50.0)))
    scale = 0.1 * plate_size / max_disp  # exaggerate so the deformation is visible

    deformed = points[:, :2] + scale * disp

    polys = []
    face_values = []
    cells_dict = grid.cells_dict
    for vtk_type, connectivity in cells_dict.items():
        ncorner = _VTK_CORNERS.get(int(vtk_type))
        if ncorner is None:
            continue
        for row in connectivity:
            corner_ids = row[:ncorner]
            polys.append(deformed[corner_ids])
            face_values.append(float(np.mean(fe["disp_mag"][corner_ids])))

    if not polys:
        raise RuntimeError("no drawable cells found for the mesh plot")

    figure, axis = plt.subplots(figsize=(7, 6))
    collection = PolyCollection(
        polys,
        array=np.asarray(face_values),
        cmap="viridis",
        edgecolors="k",
        linewidths=0.2,
    )
    axis.add_collection(collection)
    axis.autoscale_view()
    axis.set_aspect("equal")
    axis.set_xlabel("x + scale*ux (mm)")
    axis.set_ylabel("y + scale*uy (mm)")
    axis.set_title(
        f"Deformed mesh (x{scale:.0f}) - mesh size {mesh_size:g} mm\n"
        f"{len(polys)} elements, coloured by |u| (mm)"
    )
    bar = figure.colorbar(collection, ax=axis)
    bar.set_label("Displacement magnitude |u| (mm)")
    figure.tight_layout()
    figure.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


# --------------------------------------------------------------------------- #
# Convergence plots (FE vs analytical, plus error) — linear + log-log         #
# --------------------------------------------------------------------------- #
def _two_panel(series, ylabel, title, out_path, logy=True):
    """
    series: list of (label, mesh_sizes, values) tuples, one line each.
    Draws a linear panel (left) and a log-log panel (right).
    """
    figure, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(13, 5))
    for label, h, v in series:
        h = np.asarray(h, dtype=float)
        v = np.asarray(v, dtype=float)
        ax_lin.plot(h, v, marker="o", label=label)
        mask = v > 0 if logy else np.ones_like(v, dtype=bool)
        if np.any(mask):
            ax_log.plot(h[mask], v[mask], marker="o", label=label)

    ax_lin.set_title(f"{title} (linear)")
    ax_log.set_title(f"{title} (log-log)")
    ax_log.set_xscale("log")
    if logy:
        ax_log.set_yscale("log")
    for axis in (ax_lin, ax_log):
        axis.set_xlabel("Grid size h (mm)")
        axis.set_ylabel(ylabel)
        axis.grid(True, which="both")
        axis.legend(fontsize=8)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def generate_kirsch_plots(rows, plot_dir):
    """Write the Kirsch FE-vs-analytical convergence figures. Returns paths."""
    plot_dir.mkdir(parents=True, exist_ok=True)
    # Rows may come from a resumed CSV (values are strings) mixed with freshly
    # computed rows (floats); coerce mesh_size to float for a correct sort/axis.
    rows = sorted(rows, key=lambda r: float(r["mesh_size"]))
    h = [float(r["mesh_size"]) for r in rows]
    written = []

    # 1. Displacement L2 norm: FE vs analytical.
    out = plot_dir / "kirsch_displacement_l2_vs_h.png"
    _two_panel(
        [
            ("FE", h, [r["fe_displacement_l2"] for r in rows]),
            ("Kirsch analytical", h, [r["analytical_displacement_l2"] for r in rows]),
        ],
        "Displacement L2 (RMS |u|, mm)",
        "Displacement L2 norm: FE vs Kirsch",
        out,
    )
    written.append(out)

    # 2. Stress L2 norm: FE vs analytical.
    out = plot_dir / "kirsch_stress_l2_vs_h.png"
    _two_panel(
        [
            ("FE", h, [r["fe_stress_l2"] for r in rows]),
            ("Kirsch analytical", h, [r["analytical_stress_l2"] for r in rows]),
        ],
        "Stress L2 (RMS von Mises, MPa)",
        "Stress L2 norm: FE vs Kirsch",
        out,
    )
    written.append(out)

    # 3. Error L2 norms (FE - analytical) vs h.
    out = plot_dir / "kirsch_error_l2_vs_h.png"
    _two_panel(
        [
            ("Displacement error", h, [r["displacement_error_l2"] for r in rows]),
            ("Stress error", h, [r["stress_error_l2"] for r in rows]),
        ],
        "Error L2 (RMS)",
        "FE - Kirsch error L2 norm",
        out,
    )
    written.append(out)

    # 4. Relative error (%) vs h.
    out = plot_dir / "kirsch_error_percent_vs_h.png"
    _two_panel(
        [
            ("Displacement error %", h, [r["displacement_error_percent"] for r in rows]),
            ("Stress error %", h, [r["stress_error_percent"] for r in rows]),
        ],
        "Relative error (%)",
        "FE - Kirsch relative error",
        out,
    )
    written.append(out)

    return written


# --------------------------------------------------------------------------- #
# Driver                                                                       #
# --------------------------------------------------------------------------- #
def write_csv(rows, path):
    # Always write in ascending mesh-size order for a tidy, readable table.
    rows = sorted(rows, key=lambda r: float(r["mesh_size"]))
    with open(path, "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=KIRSCH_CONVERGENCE_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_existing_rows(path):
    """Read previously-saved rows (for a resumable run); [] if none/older format."""
    if not path.exists():
        return []
    with open(path, newline="") as source:
        rows = list(csv.DictReader(source))
    # Rows written before the "status" column existed are still valid results.
    for row in rows:
        row.setdefault("status", "completed")
    return rows


def completed_mesh_sizes(rows):
    """Set of mesh sizes already marked completed (skipped on a resume)."""
    done = set()
    for row in rows:
        if row.get("status") == "completed":
            try:
                done.add(float(row["mesh_size"]))
            except (KeyError, ValueError, TypeError):
                continue
    return done


def run_kirsch_convergence(mapdl, case, material, loads, study, mesh_dir,
                           restart_hook=None, skip_mesh_sizes=frozenset()):
    """
    Run the Kirsch case at every study mesh size and return the *new* result rows.

    ``mapdl``           : a launched MAPDL instance.
    ``case``            : the selected Kirsch case (must include a "radius" key).
    ``mesh_dir``        : directory for the per-mesh deformed-mesh PNGs.
    ``restart_hook``    : optional callable(mapdl) -> mapdl, used to recover a
                          crashed instance so one bad grid does not stop the sweep.
    ``skip_mesh_sizes`` : mesh sizes already completed in a previous run; these
                          are skipped so only the missing ones are re-solved.
    """
    mesh_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for mesh_size in study.mesh_sizes:
        if float(mesh_size) in skip_mesh_sizes:
            print(f"Kirsch case | mesh size {mesh_size} - skipped (already completed)")
            continue
        print(f"Kirsch case | mesh size {mesh_size}")
        try:
            mesh_summary = build_model(mapdl, case, mesh_size, material, loads, study)
            solve_time = solve_static(mapdl)
            fe = extract_fe_nodal_fields(mapdl)
            analytical = analytical_nodal_fields(fe, case, material, loads)
            rows.append(compute_norm_row(case, mesh_summary, fe, analytical, solve_time))

            mesh_png = mesh_dir / f"kirsch_deformed_mesh_h{mesh_size:g}.png"
            try:
                save_deformed_mesh_figure(mapdl, fe, case, mesh_size, mesh_png)
            except Exception as plot_error:  # visualization is best-effort
                print(f"  (deformed-mesh plot skipped: {plot_error!r})")
        except Exception as error:
            print(f"  failed at mesh size {mesh_size}: {error!r}")
            if restart_hook is not None and not getattr(mapdl, "is_alive", True):
                mapdl = restart_hook(mapdl)

    # May be empty on a resume where every mesh was already completed; the
    # caller merges these with any existing rows and validates the total.
    return rows
