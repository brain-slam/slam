"""
Sulcal depth estimation for triangular cortical meshes.

Two complementary methods are provided:

* :func:`depth_potential_function` – the original Depth Potential Function
  (DPF) of Boucher et al. (2009), which solves a regularised Laplacian system
  weighted by mean curvature.

* :func:`dpf_star` – the scale-invariant DPF* of Dieudonné et al. (2026),
  which normalises the mesh by a characteristic length derived from its
  convex-hull volume (or other size proxies) before solving.

References
----------
Boucher, M., Whitesides, S., & Evans, A. (2009).
Depth potential function for folding pattern representation, registration
and analysis.
*Medical Image Analysis*, 13(2), 203–214.
https://doi.org/10.1016/j.media.2008.09.001

Dieudonné, M., Auzias, G., Lefèvre, J. (2026).
Scale-invariant brain morphometry: application to sulcal depth.
https://arxiv.org/abs/2501.05436
"""

import warnings

import numpy as np
from scipy.sparse.linalg import lgmres

import slam.curvature as scurv
import slam.differential_geometry as sdg
import slam.utils as sutl

#: Error tolerance for the :func:`scipy.sparse.linalg.lgmres` solver.
SOLVER_TOLERANCE = 1e-6

#: Valid adaptation modes for :func:`dpf_star`.
_VALID_ADAPTATIONS = frozenset({'volume_hull', 'volume', 'surface'})


def _compute_mean_curvature(mesh):
    """Return filtered mean curvature for *mesh* (internal helper)."""
    PrincipalCurvatures, _, _ = scurv.curvatures_and_derivatives(mesh)
    mean_curv = 0.5 * (PrincipalCurvatures[0, :] + PrincipalCurvatures[1, :])
    return sutl.z_score_filtering(np.array([mean_curv]), z_thresh=3)[0]


def depth_potential_function(mesh, alphas=None, curvature=None):
    """Compute the Depth Potential Function (DPF) of a mesh.

    Solves the regularised Laplacian system of Boucher et al. (2009),
    Equation (13)::

        (α B + L/2) DPF = B (H - <H>)

    where *H* is the (filtered) mean curvature, *B* is the FEM mass matrix,
    and *L* is the FEM Laplacian.

    Parameters
    ----------
    mesh : trimesh.Trimesh
    alphas : list of float or None
        Regularisation parameters.  One DPF is computed per alpha.
        Default ``[0.03]``.
    curvature : ndarray, shape (n_vertices,) or None
        Pre-computed mean curvature.  If None, it is computed from the
        principal curvatures with z-score filtering (threshold 3).

    Returns
    -------
    dpf : list of ndarray, shape (n_vertices,)
        One DPF array per alpha value.

    References
    ----------
    Maxime Boucher et al., “Depth Potential Function for Folding
    Pattern Representation, Registration and Analysis,”
    Medical Image Analysis 13, no. 2 (2009): 203–14,
    https://doi.org/10.1016/j.media.2008.09.001.
    """
    if alphas is None:
        alphas = [0.03]
    if curvature is None:
        curvature = _compute_mean_curvature(mesh)

    L, LB = sdg.compute_mesh_laplacian(mesh, lap_type="fem")

    # Equation (13): right-hand side — be careful with the factor 2
    B = 2 * LB * (
        curvature - np.sum(curvature * LB.diagonal()) / np.sum(LB.diagonal())
    )

    dpf = []
    for alpha in alphas:
        M = alpha * LB + L / 2
        dpf_t, info = lgmres(M.tocsr(), B, rtol=SOLVER_TOLERANCE)
        if info != 0:
            warnings.warn(
                f"depth_potential_function: lgmres did not converge "
                f"(alpha={alpha}, info={info}). Result may be inaccurate.",
                RuntimeWarning, stacklevel=2,
            )
        dpf.append(dpf_t)

    return dpf


def dpf_star(mesh, alphas=None, adaptation=None, curvature=None):
    """Compute the scale-invariant Depth Potential Function (DPF*).

    DPF* normalises the mesh geometry by a characteristic length *lc* derived
    from the mesh size before solving the same system as
     :func:`depth_potential_function`.
    This makes the result independent of brain size.

    Parameters
    ----------
    mesh : trimesh.Trimesh
    alphas : list of float or None
        Regularisation parameters.  Default ``[500]``.
    adaptation : str or None
        How to derive the characteristic length *lc*:

        * ``'volume_hull'`` (default) – ``lc = volume_convex_hull^(1/3)``
        * ``'volume'``               – ``lc = mesh_volume^(1/3)``
        * ``'surface'``              – ``lc = mesh_area^(1/2)``

    curvature : ndarray, shape (n_vertices,) or None
        Pre-computed mean curvature.  If None, computed automatically.

    Returns
    -------
    dpf : list of ndarray, shape (n_vertices,)
        One DPF* array per alpha value (scale-normalised).
    lc : float
        Characteristic length used for normalisation.

    Raises
    ------
    ValueError
        If *adaptation* is not one of the valid modes.

    References
    ----------
    Maxime Dieudonné et al., “Scale-Invariant Brain Morphometry: Application
     to Sulcal Depth,” Computers in Biology and Medicine
      212 (August 2026): 111754,
      https://doi.org/10.1016/j.compbiomed.2026.111754.
      https://arxiv.org/abs/2501.05436
    """
    if alphas is None:
        alphas = [500]
    if curvature is None:
        curvature = _compute_mean_curvature(mesh)
    if adaptation is None:
        adaptation = 'volume_hull'

    if adaptation not in _VALID_ADAPTATIONS:
        raise ValueError(
            f"Unknown adaptation {adaptation!r}. "
            f"Must be one of {sorted(_VALID_ADAPTATIONS)}."
        )

    # Characteristic length
    if adaptation == 'volume_hull':
        lc = mesh.convex_hull.volume ** (1 / 3)
    elif adaptation == 'volume':
        lc = mesh.volume ** (1 / 3)
    else:  # 'surface'
        lc = mesh.area ** (1 / 2)

    # Compute Laplacian and non-dimensionalise
    L, LB = sdg.compute_mesh_laplacian(mesh)
    L_scaled = L * lc ** 2        # local copy; caller's L not affected
    curv_scaled = curvature * lc  # local copy

    B = LB * (
        curv_scaled
        - np.sum(curv_scaled * LB.diagonal()) / np.sum(LB.diagonal())
    )

    dpf = []
    for alpha in alphas:
        M = alpha * LB + L_scaled
        dpf_t, info = lgmres(M.tocsr(), B, rtol=SOLVER_TOLERANCE)
        if info != 0:
            warnings.warn(
                f"dpf_star: lgmres did not converge "
                f"(alpha={alpha}, info={info}). Result may be inaccurate.",
                RuntimeWarning, stacklevel=2,
            )
        dpf.append(dpf_t)

    return dpf, lc
