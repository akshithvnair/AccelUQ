import csv
import math


CONVERGENCE_FIELDS = [
    "representative_label",
    "case_id",
    "width",
    "height",
    "x",
    "y",
    "a",
    "b",
    "shape",
    "mesh_size",
    "hole_edge_size",
    "node_count",
    "element_count",
    "quality_passed",
    "quality_reason",
    "max_deformation",
    "max_von_mises_stress",
    "displacement_l2_norm",
    "stress_l2_norm",
    "solve_time_sec",
    "displacement_l2_error_percent",
    "stress_l2_error_percent",
    "status",
    "error",
]


def _to_float(value):
    if value in (None, ""):
        return math.nan
    return float(value)


def relative_error_percent(value, reference):
    if not math.isfinite(value) or not math.isfinite(reference):
        return math.nan
    if reference == 0:
        return 0.0 if value == 0 else math.inf
    return abs(value - reference) / abs(reference) * 100.0


def add_reference_errors(rows):
    for row in rows:
        row["displacement_l2_error_percent"] = None
        row["stress_l2_error_percent"] = None

    completed = [row for row in rows if row["status"] == "completed"]
    labels = sorted({row["representative_label"] for row in completed})

    for label in labels:
        group = [row for row in completed if row["representative_label"] == label]
        reference_row = min(group, key=lambda row: _to_float(row["mesh_size"]))
        reference_displacement = _to_float(reference_row["displacement_l2_norm"])
        reference_stress = _to_float(reference_row["stress_l2_norm"])

        for row in group:
            row["displacement_l2_error_percent"] = relative_error_percent(
                _to_float(row["displacement_l2_norm"]),
                reference_displacement,
            )
            row["stress_l2_error_percent"] = relative_error_percent(
                _to_float(row["stress_l2_norm"]),
                reference_stress,
            )

    return rows


def choose_optimal_mesh_size(rows, study):
    completed = [row for row in rows if row["status"] == "completed"]
    if not completed:
        raise RuntimeError("No completed convergence results are available.")

    representative_labels = {row["representative_label"] for row in completed}
    mesh_sizes = sorted(
        {_to_float(row["mesh_size"]) for row in completed},
        reverse=True,
    )

    for mesh_size in mesh_sizes:
        same_mesh = [
            row
            for row in completed
            if _to_float(row["mesh_size"]) == mesh_size
        ]
        if {row["representative_label"] for row in same_mesh} != representative_labels:
            continue

        displacement_ok = all(
            _to_float(row["displacement_l2_error_percent"])
            <= study.displacement_l2_error_limit_percent
            for row in same_mesh
        )
        stress_ok = all(
            _to_float(row["stress_l2_error_percent"])
            <= study.stress_l2_error_limit_percent
            for row in same_mesh
        )

        if displacement_ok and stress_ok:
            return float(mesh_size)

    return min(_to_float(row["mesh_size"]) for row in completed)


def write_convergence_csv(rows, path):
    with open(path, "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=CONVERGENCE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def save_convergence_results(rows, study):
    rows = add_reference_errors(rows)
    write_convergence_csv(rows, study.convergence_results_path)

    completed = [row for row in rows if row["status"] == "completed"]
    if not completed:
        errors = [row["error"] for row in rows if row.get("error")]
        unique_errors = list(dict.fromkeys(errors))
        error_preview = "\n".join(unique_errors[:5])
        raise RuntimeError(
            "No completed convergence results are available. "
            f"Saved error rows to {study.convergence_results_path}.\n"
            f"First errors:\n{error_preview}"
        )

    optimal_mesh_size = choose_optimal_mesh_size(rows, study)

    with open(study.optimal_mesh_path, "w") as output:
        output.write(f"Optimal mesh size: {optimal_mesh_size}\n")
        output.write(
            "Selection rule: coarsest mesh passing the L2 error limits "
            "against the finest mesh for every representative case.\n"
        )
        output.write(
            "Displacement L2 error limit (%): "
            f"{study.displacement_l2_error_limit_percent}\n"
        )
        output.write(
            "Stress L2 error limit (%): "
            f"{study.stress_l2_error_limit_percent}\n"
        )

    from . import plotting

    plotting.generate_all_plots(study.convergence_results_path, study.plot_dir)
    return rows, optimal_mesh_size
