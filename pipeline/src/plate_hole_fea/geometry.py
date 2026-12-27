from .config import DATASET, PLATE


def geometry_fits_plate(x, y, a, b, plate=PLATE, dataset=DATASET):
    clearance = dataset.edge_clearance
    return (
        x - a >= clearance
        and x + a <= plate.width - clearance
        and y - b >= clearance
        and y + b <= plate.height - clearance
    )


def validate_geometry(case, plate=PLATE, dataset=DATASET):
    width = float(case.get("width", plate.width))
    height = float(case.get("height", plate.height))
    x = float(case["x"])
    y = float(case["y"])
    a = float(case["a"])
    b = float(case["b"])

    if width != plate.width or height != plate.height:
        raise ValueError(
            f"This study uses a fixed {plate.width:g} x {plate.height:g} mm plate."
        )
    if a <= 0 or b <= 0:
        raise ValueError("Ellipse semi-axes must be positive.")

    center_min, center_max = dataset.center_range
    if not (center_min <= x <= center_max):
        raise ValueError("x must be inside the configured center range.")
    if not (center_min <= y <= center_max):
        raise ValueError("y must be inside the configured center range.")

    if not geometry_fits_plate(x, y, a, b, plate, dataset):
        raise ValueError("Ellipse overflows the plate boundary.")


def create_plate_with_elliptical_hole(mapdl, case, hole_edge_size):
    validate_geometry(case)

    width = float(case.get("width", PLATE.width))
    height = float(case.get("height", PLATE.height))
    x = float(case["x"])
    y = float(case["y"])
    a = float(case["a"])
    b = float(case["b"])

    k1 = mapdl.k("", 0, 0, 0)
    k2 = mapdl.k("", width, 0, 0)
    k3 = mapdl.k("", width, height, 0)
    k4 = mapdl.k("", 0, height, 0)

    bottom_line = mapdl.l(k1, k2)
    right_line = mapdl.l(k2, k3)
    top_line = mapdl.l(k3, k4)
    left_line = mapdl.l(k4, k1)
    plate_area = mapdl.al(bottom_line, right_line, top_line, left_line)

    mapdl.local(11, 0, x, y, 0)
    mapdl.csys(11)
    center = mapdl.k("", 0, 0, 0)
    axis = mapdl.k("", 0, 0, 1)
    hole_lines = mapdl.circle(center, 1, axis, nseg=8)
    hole_area = mapdl.al(*hole_lines)
    mapdl.arscale(hole_area, rx=a, ry=b, rz=1, imove=1)
    mapdl.csys(0)

    for line_id in hole_lines:
        mapdl.lesize(line_id, size=hole_edge_size, kforc=1)

    mapdl.asba(plate_area, hole_area)
    final_plate_area = int(mapdl.get_value("AREA", 0, "NUM", "MAX"))

    return {
        "plate_area": final_plate_area,
        "right_line": right_line,
        "hole_lines": hole_lines,
    }

