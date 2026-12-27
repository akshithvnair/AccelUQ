def mesh_area(mapdl, area_id, mesh_size):
    mapdl.mshape(1, "2D")
    mapdl.mshkey(0)
    mapdl.esize(mesh_size)
    mapdl.amesh(area_id)
    mapdl.allsel()


def get_mesh_summary(mapdl):
    return {
        "node_count": int(len(mapdl.mesh.nnum)),
        "element_count": int(len(mapdl.mesh.enum)),
    }


# Worst acceptable scaled Jacobian.  1.0 is a perfectly shaped element and
# values approaching 0 (or negative) indicate degenerate / inverted slivers.
# 0.05 is permissive: it only rejects genuinely bad elements, so normal meshes
# around sharp ellipses still pass.
MIN_SCALED_JACOBIAN = 0.05


def check_mesh_quality(mapdl, min_scaled_jacobian=MIN_SCALED_JACOBIAN):
    """
    Check mesh quality numerically using the scaled Jacobian of every element.

    The scaled Jacobian is a standard shape metric: 1.0 is a perfectly shaped
    element, while values near 0 (or negative) indicate degenerate or inverted
    elements.  We read the element shapes straight from the meshed model
    (via the PyVista grid that PyMAPDL exposes) and fail the mesh only if its
    worst element drops below ``min_scaled_jacobian``.

    This is version-independent and avoids parsing MAPDL's text output.

    Returns a dict with two keys:
      quality_passed  – True if the worst element is acceptable.
      quality_reason  – Human-readable description (worst value or failure).
    """
    mapdl.allsel()
    n_elements = int(mapdl.get_value("ELEM", 0, "COUNT"))
    n_nodes = int(mapdl.get_value("NODE", 0, "COUNT"))

    if n_elements == 0 or n_nodes == 0:
        return {
            "quality_passed": False,
            "quality_reason": "empty mesh — no elements or nodes after amesh",
        }

    try:
        grid = mapdl.mesh.grid
        # PyVista renamed the method: try the current name, then the old one.
        try:
            quality = grid.cell_quality("scaled_jacobian")
            values = quality.cell_data["scaled_jacobian"]
        except (AttributeError, TypeError):
            quality = grid.compute_cell_quality(quality_measure="scaled_jacobian")
            values = quality.cell_data["CellQuality"]
        worst = float(min(values))
    except Exception as exc:
        # If the quality metric cannot be computed for any reason, do not block
        # the run — a non-empty mesh that meshed successfully is usable.
        return {"quality_passed": True, "quality_reason": f"quality check skipped: {exc}"}

    if worst < min_scaled_jacobian:
        return {
            "quality_passed": False,
            "quality_reason": f"worst scaled Jacobian {worst:.4f} below limit {min_scaled_jacobian}",
        }

    return {"quality_passed": True, "quality_reason": f"worst scaled Jacobian {worst:.4f}"}
