import math


def _float_values(values):
    return [float(value) for value in values]


def normalized_l2_norm(values):
    values = _float_values(values)
    if not values:
        raise RuntimeError("Cannot compute an L2 norm for an empty result array.")
    return math.sqrt(sum(value * value for value in values) / len(values))


def extract_result_summary(mapdl):
    mapdl.post1()
    mapdl.set("LAST")
    mapdl.allsel()

    displacement = _float_values(
        mapdl.post_processing.nodal_displacement("NORM")
    )
    von_mises = _float_values(mapdl.post_processing.nodal_eqv_stress())

    return {
        "max_deformation": max(displacement),
        "max_von_mises_stress": max(von_mises),
        "displacement_l2_norm": normalized_l2_norm(displacement),
        "stress_l2_norm": normalized_l2_norm(von_mises),
    }
