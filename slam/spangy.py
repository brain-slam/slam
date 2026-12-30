"""Spectral Analysis of Gyrification (SPANGY)

This module implements the Spectral Analysis framework described in [1]_ and
applied in [2]_:

1. Perform spectral decomposition of a mesh — eigenvalues and eigenfunctions
   of the Laplace-Beltrami operator defined on the mesh — to obtain a
   functional basis.
2. Decompose a scalar function living on the mesh (e.g. mean curvature) in
   this functional basis.
3. Compute the power spectrum associated with the obtained spectral
   decomposition.
4. Group the power spectrum into frequency bands of interest.
5. Compute the locally dominant spectral band at every vertex.

References
----------
.. [1] D. Germanaud*, J. Lefevre*, R. Toro, C. Fischer, J. Dubois,
   L. Hertz-Pannier, J.F. Mangin, "Larger is twistier: Spectral Analysis of
   Gyrification (SPANGY) applied to adult brain size polymorphism,"
   *NeuroImage*, 63(3), 1257–1272, 2012.

.. [2] D. Germanaud, J. Lefèvre, C. Fischer, et al., "Simplified gyral
   pattern in severe developmental microcephalies? New insights from allometric
   modeling for spatial and spectral analysis of gyrification,"
   *NeuroImage*, 102(2), 317–331, 2014.
"""

import numpy as np
from scipy.sparse.linalg import eigsh

import slam.differential_geometry as sdg

#: Maximum allowed number of spectral bands (guards against near-zero Fiedler).
_MAX_NLEVELS = 20


def eigenpairs(mesh, nb_eig):
    """Compute the *nb_eig* smallest eigenpairs of the mesh Laplace-Beltrami
    operator.

    Uses the shift-invert mode of :func:`scipy.sparse.linalg.eigsh` so that
    LAPACK's efficient largest-eigenvalue routines can be exploited
    (see the `SciPy ARPACK tutorial
    <https://docs.scipy.org/doc/scipy/tutorial/arpack.html>`_).

    Parameters
    ----------
    mesh : trimesh.Trimesh
    nb_eig : int
        Number of eigenpairs to compute.

    Returns
    -------
    eig_val : ndarray, shape (nb_eig,)
        Eigenvalues in ascending order.
    eig_vec : ndarray, shape (n_vertices, nb_eig)
        Corresponding eigenvectors.
    lap_b : scipy.sparse.csr_matrix
        FEM mass matrix (returned for use in :func:`spectrum`).
    """
    lap, lap_b = sdg.compute_mesh_laplacian(mesh, lap_type='fem')
    eig_val, eig_vec = eigsh(lap.tocsr(), nb_eig, M=lap_b.tocsr(),
                             sigma=1e-6, which='LM')
    return eig_val, eig_vec, lap_b.tocsr()


def spectrum(f2analyse, mass_matrix, eig_vec, eig_val):
    """Decompose a scalar function into the Laplacian spectral basis and group
    the resulting power into frequency bands.

    Steps:

    1. Compute Fourier coefficients via the mass-matrix-corrected
     inner product.
    2. Determine the number of bands *nlevels* from the eigenvalue range.
    3. Define band extents in eigenvalue space (geometric progression).
    4. Sum squared coefficients within each band to get band power.

    Parameters
    ----------
    f2analyse : ndarray, shape (n_vertices,)
        Scalar function to analyse (e.g. filtered mean curvature).
    mass_matrix : scipy.sparse matrix
        FEM mass matrix returned by :func:`eigenpairs`.
    eig_vec : ndarray, shape (n_vertices, nb_eig)
        Eigenvectors returned by :func:`eigenpairs`.
    eig_val : ndarray, shape (nb_eig,)
        Eigenvalues returned by :func:`eigenpairs`.

    Returns
    -------
    grouped_spectrum : ndarray, shape (nlevels,)
        Power in each spectral band.
    group_indices : ndarray of int, shape (nlevels, 2)
        ``[start, end]`` eigenvector indices (inclusive) for each band.
    coefficients : ndarray, shape (nb_eig,)
        Fourier coefficients of *f2analyse*.
    nlevels : int
        Number of spectral bands.

    Raises
    ------
    ValueError
        If ``eig_val[1]`` is so small that the log-ratio would produce an
        unreasonably large number of bands.
    """
    coefficients = f2analyse.dot(mass_matrix.T.dot(eig_vec))

    if eig_val[1] <= 0:
        raise ValueError(
            f"eig_val[1] = {eig_val[1]:.2e} ≤ 0; cannot compute log-ratio "
            "for band boundaries.  The mesh may be disconnected or the "
            "Laplacian ill-conditioned."
        )
    raw_nlevels = int(0.5 * np.log(eig_val[-1] / eig_val[1]) / np.log(2)) + 2
    nlevels = min(raw_nlevels, _MAX_NLEVELS)

    grouped_spectrum = np.zeros(nlevels)
    group_indices = np.zeros((nlevels, 2), dtype=int)

    # Band 0: projection onto the first (shape) eigenvector
    grouped_spectrum[0] = coefficients[0] ** 2
    group_indices[0, :] = [0, 0]

    for k in range(nlevels - 2):
        idx_low = np.where(eig_val >= eig_val[1] * 2 ** (2 * k))[0]
        group_indices[k + 1, 0] = idx_low[0]
        idx_high = np.where(eig_val <= eig_val[1] * 2 ** (2 * (k + 1)))[0]
        group_indices[k + 1, 1] = idx_high[-1]
        sl = slice(group_indices[k + 1, 0], group_indices[k + 1, 1] + 1)
        grouped_spectrum[k + 1] = np.sum(coefficients[sl] ** 2)

    # Last band: everything after the second-to-last band
    group_indices[-1, 0] = group_indices[-2, 1] + 1
    group_indices[-1, 1] = eig_val.size - 1
    # Include the last index (use + 1 to close the slice)
    sl_last = slice(group_indices[-1, 0], group_indices[-1, 1] + 1)
    grouped_spectrum[-1] = np.sum(coefficients[sl_last] ** 2)

    return grouped_spectrum, group_indices, coefficients, nlevels


def local_dominance_map(coefficients, f2analyse, nlevels, group_indices,
                        eig_vec):
    """Compute the locally dominant spectral band at every vertex.

    For each vertex, the band that contributes the most to the local
    reconstruction of *f2analyse* is identified — separately for sulci
    (``f2analyse <= 0``) and gyri (``f2analyse > 0``).

    Parameters
    ----------
    coefficients : ndarray, shape (nb_eig,)
        Fourier coefficients from :func:`spectrum`.
    f2analyse : ndarray, shape (n_vertices,)
        Scalar function (e.g. mean curvature).
    nlevels : int
        Number of spectral bands (from :func:`spectrum`).
    group_indices : ndarray of int, shape (nlevels, 2)
        Band index extents from :func:`spectrum`.
    eig_vec : ndarray, shape (n_vertices, nb_eig)
        Eigenvectors from :func:`eigenpairs`.  **Not modified in place.**

    Returns
    -------
    loc_dom_band : ndarray, shape (n_vertices,)
        Locally dominant band index.  Positive values → gyri, negative → sulci.
    frecomposed : ndarray of float, shape (n_vertices, nlevels - 1)
        Per-band reconstruction of *f2analyse*.
    """
    N = eig_vec.shape[1]
    # Flip eigenvectors for the reverse-order indexing below; use a copy so
    # the caller's array is never modified.
    eig_vec_flipped = np.flip(eig_vec, axis=1).copy()

    frecomposed = np.zeros((len(f2analyse), nlevels - 1), dtype=float)

    for i in range(nlevels - 1):
        levels_i = np.arange(group_indices[i + 1, 0],
                             group_indices[i + 1, 1] + 1)
        col_indices = N - levels_i - 1
        f_ii = np.dot(eig_vec_flipped[:, col_indices], coefficients[levels_i])
        frecomposed[:, i] = f_ii

    loc_dom_band = np.zeros(f2analyse.shape, dtype=float)

    # Cumulative band-by-band contribution
    diff_recomposed = np.concatenate(
        [frecomposed[:, :1], np.diff(frecomposed, axis=1)], axis=1
    )

    # Sulci: negative mean curvature → band with minimum contribution
    idx_sulci = np.argmin(diff_recomposed, axis=1) + 1
    loc_dom_band[f2analyse <= 0] = -idx_sulci[f2analyse <= 0]

    # Gyri: positive mean curvature → band with maximum contribution
    idx_gyri = np.argmax(diff_recomposed, axis=1) + 1
    loc_dom_band[f2analyse > 0] = idx_gyri[f2analyse > 0]

    return loc_dom_band, frecomposed
