"""
kirsch.py
---------
Kirsch's analytical solution for an infinite plate with a small circular hole
under remote uniaxial tension.

Reference
---------
E. G. Kirsch (1898).  For an infinite plate with a circular hole of radius ``a``
subjected to a remote uniaxial tensile stress ``sigma`` applied along the
x-axis, the stresses in polar coordinates (r, theta), with theta measured from
the loading (x) axis, are:

    sigma_rr     = (s/2)(1 - a^2/r^2)
                 + (s/2)(1 + 3 a^4/r^4 - 4 a^2/r^2) cos(2 theta)

    sigma_tt     = (s/2)(1 + a^2/r^2)
                 - (s/2)(1 + 3 a^4/r^4) cos(2 theta)

    sigma_rt     = -(s/2)(1 - 3 a^4/r^4 + 2 a^2/r^2) sin(2 theta)

At the hole edge (r = a) the radial and shear stresses vanish and the hoop
stress reduces to:

    sigma_tt(a, theta) = s (1 - 2 cos(2 theta))

which is maximum at theta = 90 deg (perpendicular to the load):

    sigma_tt_max = 3 s         ->  stress concentration factor Kt = 3

and minimum at theta = 0 (along the load):  sigma_tt = -s.

The solution assumes the plate is infinite relative to the hole, so it is only
accurate when the hole is small compared with the plate and far from the edges.
"""

import math

# Theoretical stress concentration factor for a small circular hole in an
# infinite plate under uniaxial tension.
KIRSCH_KT = 3.0


def hoop_stress_at_hole(sigma, theta):
    """
    Hoop (tangential) stress on the hole edge, sigma_tt(r=a, theta).

    theta is measured in radians from the loading (x) axis.
    """
    return sigma * (1.0 - 2.0 * math.cos(2.0 * theta))


def stress_field(sigma, a, r, theta):
    """
    Full Kirsch stress state at polar location (r, theta), r >= a.

    Returns (sigma_rr, sigma_tt, sigma_rt).
    """
    if r < a:
        raise ValueError("r must be >= a (outside the hole).")

    a2 = (a / r) ** 2
    a4 = (a / r) ** 4
    c2 = math.cos(2.0 * theta)
    s2 = math.sin(2.0 * theta)

    sigma_rr = 0.5 * sigma * (1.0 - a2) + 0.5 * sigma * (1.0 + 3.0 * a4 - 4.0 * a2) * c2
    sigma_tt = 0.5 * sigma * (1.0 + a2) - 0.5 * sigma * (1.0 + 3.0 * a4) * c2
    sigma_rt = -0.5 * sigma * (1.0 - 3.0 * a4 + 2.0 * a2) * s2
    return sigma_rr, sigma_tt, sigma_rt


def max_hoop_stress(sigma):
    """Peak hoop stress at the hole edge: 3 * sigma (at theta = 90 deg)."""
    return KIRSCH_KT * sigma


def von_mises_from_polar(sigma_rr, sigma_tt, sigma_rt):
    """
    Plane-stress von Mises stress from the in-plane polar stress components.

    Von Mises is an invariant, so it can be built from any orthonormal in-plane
    axes (here r, theta) exactly as from the Cartesian components, with the
    out-of-plane stress equal to zero (plane stress):

        s_vm = sqrt(s_rr^2 - s_rr*s_tt + s_tt^2 + 3 s_rt^2)
    """
    return math.sqrt(
        sigma_rr * sigma_rr
        - sigma_rr * sigma_tt
        + sigma_tt * sigma_tt
        + 3.0 * sigma_rt * sigma_rt
    )


def von_mises_field(sigma, a, r, theta):
    """Analytical plane-stress von Mises stress at polar location (r, theta)."""
    sigma_rr, sigma_tt, sigma_rt = stress_field(sigma, a, r, theta)
    return von_mises_from_polar(sigma_rr, sigma_tt, sigma_rt)


# --------------------------------------------------------------------------- #
# Material helpers                                                             #
# --------------------------------------------------------------------------- #
def plane_stress_kappa(nu):
    """Kolosov constant for plane stress:  kappa = (3 - nu) / (1 + nu)."""
    return (3.0 - nu) / (1.0 + nu)


def shear_modulus(youngs_modulus, nu):
    """Shear modulus G = E / (2 (1 + nu))."""
    return youngs_modulus / (2.0 * (1.0 + nu))


# --------------------------------------------------------------------------- #
# Displacement field                                                          #
# --------------------------------------------------------------------------- #
def displacement_field(sigma, a, x, y, youngs_modulus, nu):
    """
    Kirsch displacement field (u_x, u_y) at a point (x, y) measured from the
    hole centre, for remote uniaxial tension ``sigma`` along the x-axis in an
    infinite plate with a hole of radius ``a`` (plane stress).

    Cartesian form (kappa = Kolosov constant, mu = shear modulus, R = a):

        u_x = (sigma R)/(8 mu) [ (r/R)(kappa+1) cos t
                                 + (2R/r)((1+kappa) cos t + cos 3t)
                                 - (2R^3/r^3) cos 3t ]

        u_y = (sigma R)/(8 mu) [ (r/R)(kappa-3) sin t
                                 + (2R/r)((1-kappa) sin t + sin 3t)
                                 - (2R^3/r^3) sin 3t ]

    The far-field limit reduces to the uniform uniaxial strain
    (eps_xx = sigma/E, eps_yy = -nu sigma/E), which is how this form was
    validated.  The result is a rigid-body-translation reference tied to the
    hole centre; callers comparing against an FE model (anchored at its own
    supports) should remove that translation first.
    """
    r = math.hypot(x, y)
    if r < a:
        # Point lies inside the hole (should not occur for real mesh nodes);
        # clamp to the hole edge so the evaluation stays finite.
        r = a
    theta = math.atan2(y, x)

    kappa = plane_stress_kappa(nu)
    mu = shear_modulus(youngs_modulus, nu)
    prefactor = sigma * a / (8.0 * mu)

    r_over_R = r / a
    R_over_r = a / r
    R3_over_r3 = R_over_r ** 3
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    cos_3t = math.cos(3.0 * theta)
    sin_3t = math.sin(3.0 * theta)

    u_x = prefactor * (
        r_over_R * (kappa + 1.0) * cos_t
        + 2.0 * R_over_r * ((1.0 + kappa) * cos_t + cos_3t)
        - 2.0 * R3_over_r3 * cos_3t
    )
    u_y = prefactor * (
        r_over_R * (kappa - 3.0) * sin_t
        + 2.0 * R_over_r * ((1.0 - kappa) * sin_t + sin_3t)
        - 2.0 * R3_over_r3 * sin_3t
    )
    return u_x, u_y


def von_mises_at_hole(sigma, theta):
    """
    Von Mises stress on the hole edge.

    The hole edge is a free surface, so sigma_rr = sigma_rt = 0 there and the
    only non-zero in-plane stress is the hoop stress.  For a uniaxial stress
    state the von Mises stress equals the magnitude of that stress.
    """
    return abs(hoop_stress_at_hole(sigma, theta))


def select_kirsch_case(cases, max_axis=2.0):
    """
    Pick the dataset case that best satisfies Kirsch's assumptions.

    Kirsch requires a *circular* hole that is *small* compared with the plate
    and located near the plate *center* (so the infinite-plate assumption and
    symmetric far field hold well).  Among the circular cases whose semi-axis is
    at most ``max_axis`` (small relative to the 50-unit plate), we choose the
    one closest to the plate center (25, 25).

    Parameters
    ----------
    cases : list of dict
        Rows read from geometry_dataset.csv.
    max_axis : float
        Upper bound on the hole radius for a case to count as "small".

    Returns
    -------
    dict
        The selected case dict, with extra keys:
          radius          - the hole radius a (= b for a circle)
          center_distance - distance of the hole center from (25, 25)
          size_ratio      - radius / half-plate-width (a / 25), a smallness gauge
    """
    plate_half = 25.0
    circles = []
    for case in cases:
        if case.get("shape") != "circle":
            continue
        a = float(case["a"])
        b = float(case["b"])
        if abs(a - b) > 1e-9:
            continue
        if a > max_axis:
            continue
        x = float(case["x"])
        y = float(case["y"])
        center_distance = math.hypot(x - plate_half, y - plate_half)
        circles.append((center_distance, a, case))

    if not circles:
        raise RuntimeError(
            f"No circular case with radius <= {max_axis} was found; "
            "loosen max_axis."
        )

    center_distance, a, case = min(circles, key=lambda item: item[0])
    selected = dict(case)
    selected["radius"] = a
    selected["center_distance"] = center_distance
    selected["size_ratio"] = a / plate_half
    return selected
