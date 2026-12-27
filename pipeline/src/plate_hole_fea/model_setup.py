from .config import PLATE


def reset_and_enter_prep7(mapdl):
    mapdl.clear()
    mapdl.prep7()


def define_element_and_material(mapdl, material):
    mapdl.et(1, "PLANE183")
    mapdl.keyopt(1, 3, 3)
    mapdl.r(1, material.thickness)
    mapdl.mp("EX", 1, material.youngs_modulus)
    mapdl.mp("PRXY", 1, material.poisson_ratio)


def apply_uniaxial_constraints(mapdl):
    """
    Apply the classic uniaxial-tension supports on the left edge.

    The left edge is a roller: every node is fixed in x (UX = 0) but free to
    slide in y, so the plate can contract vertically (Poisson effect) without
    any artificial stress at the edge.  A single node on that edge is also
    pinned in y (UY = 0) to remove the remaining vertical rigid-body motion.

    The top, bottom, and right edges are left free; the right edge carries the
    tensile load.
    """
    tolerance = max(PLATE.width, PLATE.height) * 1e-8

    mapdl.allsel()
    mapdl.nsel("S", "LOC", "X", 0)
    mapdl.d("ALL", "UX", 0)               # roller: fix x, leave y free

    # Pin the single left-edge node nearest mid-height in y to stop vertical
    # rigid-body motion without restricting deformation.
    node_ids = mapdl.mesh.nnum
    coordinates = mapdl.mesh.nodes
    left_edge_nodes = [
        (int(node_id), float(coordinate[1]))
        for node_id, coordinate in zip(node_ids, coordinates)
        if abs(float(coordinate[0])) <= tolerance
    ]
    if not left_edge_nodes:
        raise RuntimeError("No nodes were found on the left plate edge.")

    center_y = PLATE.height / 2
    anchor_node_id, _ = min(
        left_edge_nodes,
        key=lambda item: abs(item[1] - center_y),
    )
    mapdl.d(anchor_node_id, "UY", 0)
    mapdl.allsel()


def apply_tensile_load(mapdl, right_line, loads):
    """
    Apply outward tension on the right edge only.

    A negative pressure acts opposite to the face's outward normal, i.e. it
    pulls the face outward, stretching the plate in the +x direction.  With the
    left edge held by a roller, this produces a clean uniaxial tension field.
    """
    mapdl.sfl(right_line, "PRES", -loads.remote_stress)
