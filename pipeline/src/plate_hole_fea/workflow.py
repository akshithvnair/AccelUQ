from .geometry import create_plate_with_elliptical_hole
from .meshing import check_mesh_quality, get_mesh_summary, mesh_area
from .model_setup import (
    apply_tensile_load,
    apply_uniaxial_constraints,
    define_element_and_material,
    reset_and_enter_prep7,
)


def hole_edge_size(case, mesh_size, study):
    minor_axis = min(float(case["a"]), float(case["b"]))
    return min(float(mesh_size), minor_axis / study.hole_edge_divisions)


def build_model(mapdl, case, mesh_size, material, loads, study,
                hole_edge_size_override=None, return_geometry=False):
    local_hole_size = (
        hole_edge_size_override
        if hole_edge_size_override is not None
        else hole_edge_size(case, mesh_size, study)
    )

    reset_and_enter_prep7(mapdl)
    define_element_and_material(mapdl, material)
    geometry = create_plate_with_elliptical_hole(
        mapdl, case, hole_edge_size=local_hole_size
    )
    mesh_area(mapdl, geometry["plate_area"], mesh_size)
    mesh_summary = get_mesh_summary(mapdl)
    quality = check_mesh_quality(mapdl)
    apply_uniaxial_constraints(mapdl)
    apply_tensile_load(mapdl, geometry["right_line"], loads)
    mapdl.finish()

    summary = {
        "mesh_size": float(mesh_size),
        "hole_edge_size": float(local_hole_size),
        **mesh_summary,
        **quality,
    }
    # Optionally hand back the geometry (hole edge lines etc.) for callers that
    # need to select the hole-boundary nodes.  Kept off by default so existing
    # callers get the same flat summary dict they always did.
    if return_geometry:
        return summary, geometry
    return summary
