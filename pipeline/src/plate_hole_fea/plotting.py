"""
plotting.py
-----------
Convergence plots generated from grid_convergence_results.csv.

For every representative case this produces, against the grid size h:

  * displacement and stress (L2 norms) vs h
  * absolute error of displacement and stress vs h
  * relative error (%) of displacement and stress vs h
  * solve time vs h

Each quantity is drawn on both a linear and a log-log scale.

Error definition
----------------
The reference solution is taken to be the **finest** mesh (smallest h) — the
standard convergence reference, since the finest grid is the best available
approximation of the true solution:

    absolute_error(h) = | value(h) - value(h_finest) |
    relative_error(h) = absolute_error(h) / | value(h_finest) | * 100

(This matches the reference used by the optimal-mesh selection in convergence.py.)
"""

import csv

import matplotlib

matplotlib.use("Agg")  # headless backend for clusters with no display
import matplotlib.pyplot as plt


REFERENCE = "finest"  # "finest" or "coarsest" reference for the error plots


# --------------------------------------------------------------------------- #
# Data loading and grouping                                                    #
# --------------------------------------------------------------------------- #
def _read_completed(results_path):
    with open(results_path, newline="") as source:
        return [
            row for row in csv.DictReader(source) if row.get("status") == "completed"
        ]


def _group_by_label(rows):
    """Group completed rows by representative label, sorted by mesh size."""
    groups = {}
    for row in rows:
        groups.setdefault(row["representative_label"], []).append(row)
    for group in groups.values():
        group.sort(key=lambda row: float(row["mesh_size"]))
    return groups


def _series(group, field):
    """Return (mesh_sizes, values) for one numeric field of a label group."""
    mesh_sizes, values = [], []
    for row in group:
        value = row.get(field)
        if value in (None, ""):
            continue
        mesh_sizes.append(float(row["mesh_size"]))
        values.append(float(value))
    return mesh_sizes, values


def _reference_value(mesh_sizes, values, reference=REFERENCE):
    """Value at the reference mesh (coarsest = max h, finest = min h)."""
    target_h = max(mesh_sizes) if reference == "coarsest" else min(mesh_sizes)
    return values[mesh_sizes.index(target_h)]


def _errors(mesh_sizes, values, reference=REFERENCE):
    """Return (mesh_sizes, absolute_errors, relative_errors_percent)."""
    ref = _reference_value(mesh_sizes, values, reference)
    abs_err = [abs(v - ref) for v in values]
    rel_err = [(e / abs(ref) * 100.0) if ref != 0 else 0.0 for e in abs_err]
    return mesh_sizes, abs_err, rel_err


# --------------------------------------------------------------------------- #
# Generic two-panel (linear + log-log) plotter                                #
# --------------------------------------------------------------------------- #
def _plot_linear_and_loglog(groups, ylabel, title, out_path,
                            drop_nonpositive=False):
    """
    Plot the given per-label series vs mesh size, on a linear axis (left) and a
    log-log axis (right).  One line per representative case.

    ``groups`` maps each label to a (mesh_sizes, values) tuple.

    drop_nonpositive: skip points with value <= 0 (needed for the log-log error
    plots, where the reference mesh has an error of exactly 0).
    """
    figure, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(13, 5))

    for label, group in sorted(groups.items()):
        mesh_sizes, values = group
        if not mesh_sizes:
            continue
        ax_lin.plot(mesh_sizes, values, marker="o", label=label)

        if drop_nonpositive:
            pairs = [(h, v) for h, v in zip(mesh_sizes, values) if v > 0]
            if not pairs:
                continue
            log_h, log_v = zip(*pairs)
        else:
            log_h, log_v = mesh_sizes, values
        ax_log.plot(log_h, log_v, marker="o", label=label)

    ax_lin.set_title(f"{title} (linear)")
    ax_log.set_title(f"{title} (log-log)")
    ax_log.set_xscale("log")
    ax_log.set_yscale("log")
    for axis in (ax_lin, ax_log):
        axis.set_xlabel("Grid size h")
        axis.set_ylabel(ylabel)
        axis.grid(True, which="both")

    handles, labels = ax_lin.get_legend_handles_labels()
    figure.legend(handles, labels, loc="center left",
                  bbox_to_anchor=(1.0, 0.5), fontsize=8)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


# --------------------------------------------------------------------------- #
# Individual figure builders                                                   #
# --------------------------------------------------------------------------- #
def _quantity_groups(label_groups, field):
    return {label: _series(group, field) for label, group in label_groups.items()}


def _error_groups(label_groups, field, which, reference=REFERENCE):
    """which = 'abs' or 'rel'."""
    out = {}
    for label, group in label_groups.items():
        mesh_sizes, values = _series(group, field)
        if not mesh_sizes:
            out[label] = ([], [])
            continue
        h, abs_err, rel_err = _errors(mesh_sizes, values, reference)
        out[label] = (h, abs_err if which == "abs" else rel_err)
    return out


def generate_all_plots(results_path, plot_dir, reference=REFERENCE):
    """
    Read the convergence CSV and write all convergence figures to plot_dir.

    Returns the list of written file paths.
    """
    plot_dir.mkdir(parents=True, exist_ok=True)
    label_groups = _group_by_label(_read_completed(results_path))
    if not label_groups:
        raise RuntimeError("No completed rows in the convergence results.")

    written = []

    # 1. Displacement L2 norm vs h
    out = plot_dir / "displacement_vs_h.png"
    _plot_linear_and_loglog(
        _quantity_groups(label_groups, "displacement_l2_norm"),
        "Displacement L2 norm", "Displacement vs grid size", out,
    )
    written.append(out)

    # 2. Stress L2 norm vs h
    out = plot_dir / "stress_vs_h.png"
    _plot_linear_and_loglog(
        _quantity_groups(label_groups, "stress_l2_norm"),
        "Stress L2 norm", "Stress vs grid size", out,
    )
    written.append(out)

    # 3. Absolute error of displacement vs h
    out = plot_dir / "displacement_abs_error_vs_h.png"
    _plot_linear_and_loglog(
        _error_groups(label_groups, "displacement_l2_norm", "abs", reference),
        "Absolute error", f"Displacement absolute error ({reference} ref)", out,
        drop_nonpositive=True,
    )
    written.append(out)

    # 4. Relative error of displacement vs h
    out = plot_dir / "displacement_rel_error_vs_h.png"
    _plot_linear_and_loglog(
        _error_groups(label_groups, "displacement_l2_norm", "rel", reference),
        "Relative error (%)", f"Displacement relative error ({reference} ref)", out,
        drop_nonpositive=True,
    )
    written.append(out)

    # 5. Absolute error of stress vs h
    out = plot_dir / "stress_abs_error_vs_h.png"
    _plot_linear_and_loglog(
        _error_groups(label_groups, "stress_l2_norm", "abs", reference),
        "Absolute error", f"Stress absolute error ({reference} ref)", out,
        drop_nonpositive=True,
    )
    written.append(out)

    # 6. Relative error of stress vs h
    out = plot_dir / "stress_rel_error_vs_h.png"
    _plot_linear_and_loglog(
        _error_groups(label_groups, "stress_l2_norm", "rel", reference),
        "Relative error (%)", f"Stress relative error ({reference} ref)", out,
        drop_nonpositive=True,
    )
    written.append(out)

    # 7. Solve time vs h
    out = plot_dir / "time_vs_h.png"
    _plot_linear_and_loglog(
        _quantity_groups(label_groups, "solve_time_sec"),
        "Solve time (s)", "Solve time vs grid size", out,
    )
    written.append(out)

    return written
