"""
sampling.py
-----------
Helpers for building the GAOT / rigno-style elasticity dataset from the solved
plate-with-hole cases.

Two pure-NumPy pieces (testable without MAPDL):

  * ``sample_node_indices`` — pick a fixed number of nodes per case: keep *all*
    hole-edge nodes (where the stress concentrates), then fill the rest with a
    reproducible random draw from the interior nodes.

  * ``signed_distance_to_ellipse`` — the per-node input feature ``c = d``: the
    SIGNED distance from each node to the elliptical hole boundary.

The MAPDL-specific step of finding which nodes lie on the hole edge lives in the
driver script (it uses line selection); this module only needs the resulting
boolean mask and the node coordinates.
"""

import numpy as np


def sample_node_indices(is_boundary, n_points=2048, seed=0):
    """
    Return exactly ``n_points`` node indices: all hole-edge nodes plus a
    reproducible random selection of interior nodes.

    Parameters
    ----------
    is_boundary : array of bool, shape (n_nodes,)
        True for nodes lying on the hole edge.
    n_points : int
        Number of nodes to keep per case (fixed across all cases).
    seed : int
        RNG seed (use the case_id for per-case reproducibility).

    Returns
    -------
    numpy.ndarray of int, shape (n_points,), sorted ascending.
    """
    is_boundary = np.asarray(is_boundary, dtype=bool)
    boundary_idx = np.flatnonzero(is_boundary)
    interior_idx = np.flatnonzero(~is_boundary)
    rng = np.random.default_rng(seed)

    if boundary_idx.size >= n_points:
        # Unusually many edge nodes: subsample them down to n_points.
        return np.sort(rng.choice(boundary_idx, size=n_points, replace=False))

    n_needed = n_points - boundary_idx.size
    # replace=True only if there are somehow too few interior nodes.
    replace = interior_idx.size < n_needed
    picked = rng.choice(interior_idx, size=n_needed, replace=replace)
    return np.sort(np.concatenate([boundary_idx, picked]))


def signed_distance_to_ellipse(coords, center, a, b,
                               n_boundary=720, material_positive=True):
    """
    Signed distance from each point to the ellipse (hole) boundary.

    Sign convention (standard signed-distance-field of the hole):
        > 0  in the material (outside the ellipse)
        < 0  inside the hole  (nodes never fall here, since the hole is a void)
        = 0  on the hole edge
    Set ``material_positive=False`` to flip the sign.

    The magnitude is the Euclidean distance to the ellipse edge, computed as the
    minimum distance to a dense set of ``n_boundary`` points sampled on the
    ellipse (accurate and dependency-free).  The inside/outside sign comes from
    the implicit ellipse function g = ((x-x0)/a)^2 + ((y-y0)/b)^2 - 1.

    ``coords`` : (P, 2) node coordinates, in the same length units you want the
    distance in (e.g. normalized [0, 1] to match the stored ``x``).
    ``center`` : (x0, y0) ellipse centre in the same units.
    ``a``, ``b`` : ellipse semi-axes in the same units.

    Returns (P,) signed distances.
    """
    coords = np.asarray(coords, dtype=float)
    x0, y0 = center

    theta = np.linspace(0.0, 2.0 * np.pi, n_boundary, endpoint=False)
    boundary = np.column_stack([x0 + a * np.cos(theta), y0 + b * np.sin(theta)])

    # (P, M) squared distances from every node to every boundary sample.
    diff_x = coords[:, 0][:, None] - boundary[:, 0][None, :]
    diff_y = coords[:, 1][:, None] - boundary[:, 1][None, :]
    dist = np.sqrt((diff_x * diff_x + diff_y * diff_y).min(axis=1))

    g = ((coords[:, 0] - x0) / a) ** 2 + ((coords[:, 1] - y0) / b) ** 2 - 1.0
    sign = np.where(g >= 0.0, 1.0, -1.0)
    if not material_positive:
        sign = -sign

    return sign * dist
