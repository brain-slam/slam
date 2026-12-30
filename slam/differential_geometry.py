"""
Differential geometry tools for triangular meshes.

Functions
---------
compute_mesh_weights       : cotangent / mean-value / authalic weight matrix
compute_mesh_laplacian     : FEM / conformal Laplace-Beltrami operator
mesh_laplacian_eigenvectors: first k non-trivial eigenvectors
laplacian_mesh_smoothing   : heat-equation smoothing of mesh vertices
laplacian_texture_smoothing: heat-equation smoothing of a scalar texture
laplacian_smoothing        : low-level iterative solver (vertices or texture)
triangle_gradient          : per-triangle gradient (slow; prefer gradient_fast)
gradient                   : per-vertex gradient (slow; prefer gradient_fast)
gradient_fast              : vectorised per-vertex gradient
norm_gradient              : L2 norm of gradient_fast output
cross_product              : vectorised cross product helper
"""

import warnings

import numpy as np
from scipy import sparse
import scipy.stats.stats as sss
from scipy.sparse.linalg import lgmres, eigsh
import trimesh

# ------------------------------------------------------------------
# module-level constants
# ------------------------------------------------------------------
#: tolerance for the lgmres iterative solver
solver_tolerance = 1e-6

#: weight types accepted by compute_mesh_weights
_VALID_WEIGHT_TYPES = {"conformal", "fem", "meanvalue", "authalic"}


# ------------------------------------------------------------------
def mesh_laplacian_eigenvectors(mesh, nb_vectors=1):
    """Return the first *nb_vectors* non-trivial eigenvectors of the
    FEM Laplace-Beltrami operator of *mesh*.

    Parameters
    ----------
    mesh : trimesh.Trimesh
    nb_vectors : int
        Number of eigenvectors to return (excluding the trivial one).

    Returns
    -------
    v : ndarray, shape (n_vertices, nb_vectors)
    """
    lap, lap_b = compute_mesh_laplacian(mesh, lap_type="fem")
    w, v = eigsh(lap.tocsr(), nb_vectors + 1,
                 M=lap_b.tocsr(), sigma=solver_tolerance)
    return v[:, 1:]


# ------------------------------------------------------------------
def laplacian_mesh_smoothing(mesh, nb_iter, dt, volume_preservation=False,
                             verbose=False):
    """Smooth mesh vertices by solving the heat
    equation with the FEM Laplacian.

    Uses an implicit Euler scheme:
        B (X^{n+1} - X^n) / dt + L X^{n+1} = 0

    Reference
    ---------
    Taubin, G. (1995). A signal processing approach to fair surface design.
    SIGGRAPH '95, pp. 351-358.

    Parameters
    ----------
    mesh : trimesh.Trimesh
    nb_iter : int
        Number of smoothing iterations.
    dt : float
        Time step (controls smoothing strength per iteration).
    volume_preservation : bool
        If True, rescale the smoothed mesh to preserve the original volume.
    verbose : bool
        If True, print iteration progress.

    Returns
    -------
    trimesh.Trimesh
        New mesh with smoothed vertex positions.
    """
    lap, lap_b = compute_mesh_laplacian(mesh, lap_type="fem",
                                        verbose=verbose)
    smoothed_vert = laplacian_smoothing(
        mesh.vertices, lap, lap_b, nb_iter, dt, verbose=verbose)
    if volume_preservation:
        vol_ini = mesh.volume
        vol_new = trimesh.triangles.mass_properties(
            smoothed_vert[mesh.faces], skip_inertia=True
        )["volume"]
        smoothed_vert *= (vol_ini / vol_new) ** (1.0 / 3.0)
    return trimesh.Trimesh(
        faces=mesh.faces,
        vertices=smoothed_vert,
        metadata=mesh.metadata,
        process=False,
    )


# ------------------------------------------------------------------
def laplacian_texture_smoothing(mesh, tex, nb_iter, dt, verbose=False):
    """Smooth a scalar texture by solving the heat equation with the FEM
    Laplacian.

    Parameters
    ----------
    mesh : trimesh.Trimesh
    tex : ndarray, shape (n_vertices,) or (n_vertices, k)
    nb_iter : int
    dt : float
    verbose : bool

    Returns
    -------
    ndarray  same shape as *tex*
    """
    lap, lap_b = compute_mesh_laplacian(mesh, lap_type="fem",
                                        verbose=verbose)
    return laplacian_smoothing(tex, lap, lap_b, nb_iter, dt, verbose=verbose)


# ------------------------------------------------------------------
def laplacian_smoothing(texture_data, lap, lap_b, nb_iter, dt,
                        verbose=False):
    """Implicit-Euler iterative smoother (vertices or scalar texture).

    Solves  (B + dt*L) X^{n+1} = B X^n  for *nb_iter* steps.

    Parameters
    ----------
    texture_data : ndarray, shape (N,) or (N, k)
    lap : sparse matrix  Laplacian L
    lap_b : sparse matrix  mass matrix B
    nb_iter : int
    dt : float
    verbose : bool
        If True, print iteration index every ``max(1, nb_iter // 10)`` steps.

    Returns
    -------
    ndarray  same shape as *texture_data*
    """
    mod = max(1, nb_iter // 10)
    M = lap_b + dt * lap
    M_csr = M.tocsr()
    for i in range(nb_iter):
        texture_data = lap_b * texture_data
        if texture_data.ndim > 1:
            for d in range(texture_data.shape[1]):
                texture_data[:, d], _ = lgmres(
                    M_csr, texture_data[:, d], rtol=solver_tolerance
                )
        else:
            texture_data, _ = lgmres(
                M_csr, texture_data, rtol=solver_tolerance)
        if verbose and i % mod == 0:
            print(f"  laplacian_smoothing: iter {i}/{nb_iter}")
    return texture_data


# ------------------------------------------------------------------
def compute_mesh_weights(
    mesh, weight_type="conformal", cot_threshold=None, z_threshold=None,
    verbose=False
):
    """Compute a sparse weight matrix for the mesh.

    W is a sparse weight matrix where W[i, j] = 0 when vertices i and j
    are not connected.  Four weight types are supported:

    * ``'conformal'`` / ``'fem'`` : cotangent weights (Laplace-Beltrami)
    * ``'meanvalue'``             : mean-value weights
    * ``'authalic'``              : authalic weights

    References
    ----------
    Desbrun et al. (2002). Intrinsic parameterizations of surface meshes.
    *Computer Graphics Forum*, 21(3), 209-218.
    https://doi.org/10.1111/1467-8659.00580

    Reuter et al. (2009). Discrete Laplace-Beltrami operators for shape
    analysis and segmentation. *Computers & Graphics*, 33(3), 381-390.
    https://doi.org/10.1016/j.cag.2009.03.005

    Parameters
    ----------
    mesh : trimesh.Trimesh
    weight_type : str
        One of ``'conformal'``, ``'fem'``, ``'meanvalue'``, ``'authalic'``.
    cot_threshold : float or None
        If provided, negative cotangent weights are clamped to this value.
    z_threshold : float or None
        If provided, weights whose z-score exceeds this threshold are
        replaced by the mean weight.
    verbose : bool
        If True, emit diagnostic messages via warnings.

    Returns
    -------
    W : scipy.sparse.csr_matrix   weight matrix
    femB : scipy.sparse.csr_matrix  FEM mass matrix (zero for non-fem types)
    """
    if weight_type not in _VALID_WEIGHT_TYPES:
        raise ValueError(
            f"Unknown weight_type {weight_type!r}. "
            f"Must be one of {sorted(_VALID_WEIGHT_TYPES)}."
        )

    vert = mesh.vertices
    poly = mesh.faces
    Nbv = vert.shape[0]
    W = sparse.lil_matrix((Nbv, Nbv))
    femB = sparse.lil_matrix((Nbv, Nbv))

    if weight_type in ("conformal", "fem"):
        threshold = 0.0001
        threshold_needed = 0
        for i in range(3):
            i1 = np.mod(i, 3)
            i2 = np.mod(i + 1, 3)
            i3 = np.mod(i + 2, 3)
            pp = vert[poly[:, i2], :] - vert[poly[:, i1], :]
            qq = vert[poly[:, i3], :] - vert[poly[:, i1], :]
            cr = np.cross(pp, qq)
            area = np.sqrt(np.sum(cr ** 2, axis=1)) / 2
            noqq = np.sqrt(np.sum(qq * qq, axis=1))
            nopp = np.sqrt(np.sum(pp * pp, axis=1))
            thersh_nopp = np.where(nopp < threshold)[0]
            thersh_noqq = np.where(noqq < threshold)[0]
            if len(thersh_nopp) > 0:
                nopp[thersh_nopp] = threshold
                threshold_needed += len(thersh_nopp)
            if len(thersh_noqq) > 0:
                noqq[thersh_noqq] = threshold
                threshold_needed += len(thersh_noqq)
            pp = pp / np.vstack((nopp, np.vstack((nopp, nopp)))).T
            qq = qq / np.vstack((noqq, np.vstack((noqq, noqq)))).T
            ang = np.arccos(np.clip(np.sum(pp * qq, axis=1), -1.0, 1.0))
            # prevent zero angles → infinite cotangent
            inds_zeros = np.where(ang == 0)[0]
            ang[inds_zeros] = threshold
            threshold_needed_angle = len(inds_zeros)
            cot = 1.0 / np.tan(ang)
            if cot_threshold is not None:
                thresh_inds = cot < 0
                cot[thresh_inds] = cot_threshold
                threshold_needed_angle += np.count_nonzero(thresh_inds)
            W += sparse.coo_matrix(
                (cot, (poly[:, i2], poly[:, i3])), shape=(Nbv, Nbv))
            W += sparse.coo_matrix(
                (cot, (poly[:, i3], poly[:, i2])), shape=(Nbv, Nbv))
            femB += sparse.coo_matrix(
                (area / 12, (poly[:, i2], poly[:, i3])), shape=(Nbv, Nbv))
            femB += sparse.coo_matrix(
                (area / 12, (poly[:, i3], poly[:, i2])), shape=(Nbv, Nbv))

        nnz = W.nnz
        if z_threshold is not None and nnz > 0:
            z_weights = sss.zscore(W.data)
            inds_out = np.where(np.abs(z_weights) > z_threshold)[0]
            W.data[inds_out] = np.mean(W.data)
            if verbose:
                warnings.warn(
                    f"Z-score threshold replaced {len(inds_out)} / {nnz} "
                    f"({100*len(inds_out)/nnz:.2f} %) weight values.",
                    UserWarning, stacklevel=2,
                )
        if verbose:
            warnings.warn(
                f"Edge-length threshold applied to {threshold_needed} / {nnz} "
                f"({100*threshold_needed/nnz:.2f} %) edges.",
                UserWarning, stacklevel=2,
            )
            if cot_threshold is not None:
                warnings.warn(
                    f"Cotangent threshold applied "
                    f"to {threshold_needed_angle} / {nnz} "
                    f"({100*threshold_needed_angle/nnz:.2f} %) angles.",
                    UserWarning, stacklevel=2,
                )

    elif weight_type == "meanvalue":
        for i in range(3):
            i1 = np.mod(i, 3)
            i2 = np.mod(i + 1, 3)
            i3 = np.mod(i + 2, 3)
            pp = vert[poly[:, i2], :] - vert[poly[:, i1], :]
            qq = vert[poly[:, i3], :] - vert[poly[:, i1], :]
            rr = vert[poly[:, i2], :] - vert[poly[:, i3], :]
            noqq = np.sqrt(np.sum(qq * qq, axis=1))
            nopp = np.sqrt(np.sum(pp * pp, axis=1))
            norr = np.sqrt(np.sum(rr * rr, axis=1))
            pp = pp / np.vstack((nopp, np.vstack((nopp, nopp)))).T
            qq = qq / np.vstack((noqq, np.vstack((noqq, noqq)))).T
            rr = rr / np.vstack((norr, np.vstack((norr, norr)))).T
            angi1 = np.arccos(np.clip(np.sum(pp * qq, axis=1), -1., 1.)) / 2
            qq = -qq
            angi2 = np.arccos(np.clip(np.sum(rr * qq, axis=1), -1., 1.)) / 2
            W += sparse.coo_matrix(
                (np.tan(angi1) / norr, (poly[:, i1], poly[:, i3])),
                shape=(Nbv, Nbv))
            W += sparse.coo_matrix(
                (np.tan(angi2) / norr, (poly[:, i3], poly[:, i1])),
                shape=(Nbv, Nbv))

    elif weight_type == "authalic":
        for i in range(3):
            i1 = np.mod(i, 3)
            i2 = np.mod(i + 1, 3)
            i3 = np.mod(i + 2, 3)
            pp = vert[poly[:, i2], :] - vert[poly[:, i1], :]
            qq = vert[poly[:, i3], :] - vert[poly[:, i1], :]
            rr = vert[poly[:, i2], :] - vert[poly[:, i3], :]
            noqq = np.sqrt(np.sum(qq * qq, axis=1))
            nopp = np.sqrt(np.sum(pp * pp, axis=1))
            norr = np.sqrt(np.sum(rr * rr, axis=1))
            pp = pp / np.vstack((nopp, np.vstack((nopp, nopp)))).T
            qq = qq / np.vstack((noqq, np.vstack((noqq, noqq)))).T
            rr = rr / np.vstack((norr, np.vstack((norr, norr)))).T
            angi1 = np.arccos(np.clip(np.sum(pp * qq, axis=1), -1., 1.)) / 2
            cot1 = 1.0 / np.tan(angi1)
            qq = -qq
            angi2 = np.arccos(np.clip(np.sum(rr * qq, axis=1), -1., 1.)) / 2
            cot2 = 1.0 / np.tan(angi2)
            W += sparse.coo_matrix(
                (cot1 / norr ** 2, (poly[:, i3], poly[:, i1])),
                shape=(Nbv, Nbv))
            W += sparse.coo_matrix(
                (cot2 / norr ** 2, (poly[:, i1], poly[:, i3])),
                shape=(Nbv, Nbv))

    # Diagnostic NaN / negative count
    if W.nnz > 0:
        li = np.hstack(W.data)
        nb_nan = int(np.sum(np.isnan(li)))
        nb_neg = int(np.sum(li < 0))
        if verbose:
            warnings.warn(
                f"Weight matrix: {nb_nan} NaN ({100*nb_nan/W.nnz:.2f} %), "
                f"{nb_neg} negative ({100*nb_neg/W.nnz:.2f} %).",
                UserWarning, stacklevel=2,
            )

    return W.tocsr(), femB.tocsr()


# ------------------------------------------------------------------
def compute_mesh_laplacian(mesh, weights=None, fem_b=None,
                           lap_type="conformal", verbose=False):
    """Compute the Laplace-Beltrami operator of *mesh*.

    Parameters
    ----------
    mesh : trimesh.Trimesh
    weights : sparse matrix or None
        Pre-computed weight matrix.  If None, it is computed from *lap_type*.
    fem_b : sparse matrix or None
        Pre-computed FEM mass matrix.  Required when *weights* is provided.
    lap_type : str
        Weight type passed to ``compute_mesh_weights`` when *weights* is None.
    verbose : bool
        If True, emit diagnostic messages.

    Returns
    -------
    L : scipy.sparse.lil_matrix   Laplacian
    B : scipy.sparse.lil_matrix   mass matrix
    """
    if weights is None:
        weights, fem_b = compute_mesh_weights(
            mesh, weight_type=lap_type, verbose=verbose)

    if lap_type == "fem":
        weights = weights.copy()
        weights.data = weights.data / 2

    N = weights.shape[0]
    sB = fem_b.sum(axis=0)
    diaB = sparse.dia_matrix((sB, 0), shape=(N, N))
    B = sparse.lil_matrix(diaB + fem_b)
    s = weights.sum(axis=0)
    dia = sparse.dia_matrix((s, 0), shape=(N, N))
    L = sparse.lil_matrix(dia - weights)

    if verbose:
        li = np.hstack(L.data)
        n_nan = int(np.sum(np.isnan(li)))
        n_inf = int(np.sum(np.isinf(li)))
        if n_nan or n_inf:
            warnings.warn(
                f"Laplacian: {n_nan} NaN, {n_inf} Inf entries.",
                RuntimeWarning, stacklevel=2,
            )

    return L, B


# ------------------------------------------------------------------
def cross_product(vec1, vec2):
    """Vectorised cross product for arrays of shape (N, 3).

    Parameters
    ----------
    vec1, vec2 : ndarray, shape (N, 3)

    Returns
    -------
    ndarray, shape (N, 3)
    """
    if vec1.shape != vec2.shape:
        raise ValueError(
            f"Shape mismatch: vec1 {vec1.shape} vs vec2 {vec2.shape}")
    res = np.empty_like(vec1)
    res[:, 0] = vec1[:, 1] * vec2[:, 2] - vec1[:, 2] * vec2[:, 1]
    res[:, 1] = vec1[:, 2] * vec2[:, 0] - vec1[:, 0] * vec2[:, 2]
    res[:, 2] = vec1[:, 0] * vec2[:, 1] - vec1[:, 1] * vec2[:, 0]
    return res


# ------------------------------------------------------------------
def gradient_fast(mesh, texture_array):
    """Vectorised per-vertex gradient of a scalar texture.

    Gradient is computed per triangle using the formula::

        grad(f) = -(1/2A) N × (f_i e_{jk} + f_j e_{ki} + f_k e_{ij})

    and averaged over incident triangles (mean of triangle gradients).

    Reference
    ---------
    http://dgd.service.tu-berlin.de/wordpress/vismathws10/2012/10/
    17/gradient-of-scalar-functions/

    Parameters
    ----------
    mesh : trimesh.Trimesh
    texture_array : ndarray, shape (n_vertices,)

    Returns
    -------
    ndarray, shape (n_vertices, 3)
        Gradient evaluated at each vertex.
    """
    n_tri = mesh.faces.shape[0]
    n_vertex = mesh.vertices.shape[0]
    texture = texture_array.reshape((n_vertex, 1))

    e_ij = mesh.vertices[mesh.faces[:, 1]] - mesh.vertices[mesh.faces[:, 0]]
    e_ki = mesh.vertices[mesh.faces[:, 0]] - mesh.vertices[mesh.faces[:, 2]]
    e_jk = mesh.vertices[mesh.faces[:, 2]] - mesh.vertices[mesh.faces[:, 1]]

    N_vec = cross_product(e_ij, e_jk)
    A = 0.5 * np.linalg.norm(N_vec, axis=1)

    # Guard against degenerate (zero-area) faces
    degenerate = A == 0
    if np.any(degenerate):
        warnings.warn(
            f"gradient_fast: {int(degenerate.sum())} degenerate (zero-area) "
            "faces detected; their contribution is set to zero.",
            RuntimeWarning, stacklevel=2,
        )
        A[degenerate] = np.finfo(float).eps

    A = A.reshape((n_tri, 1))
    N_unit = N_vec / (2 * A)

    grad_triangle = (
        texture[mesh.faces[:, 0]] * e_jk
        + texture[mesh.faces[:, 1]] * e_ki
        + texture[mesh.faces[:, 2]] * e_ij
    )
    grad_triangle = cross_product(N_unit, grad_triangle) / (2 * A)

    # Accumulate from faces to vertices
    grad_vertex = mesh.faces_sparse * grad_triangle
    grad_vertex = grad_vertex * (1 / mesh.vertex_degree).reshape((n_vertex, 1))

    return grad_vertex


# ------------------------------------------------------------------
def triangle_gradient(mesh, texture_array):
    """Compute per-triangle gradient (Python loop; slow for large meshes).

    .. deprecated::
        Use :func:`gradient_fast` for the vectorised equivalent.  This
        function is kept for reference and will be removed in a future
        version.

    Parameters
    ----------
    mesh : trimesh.Trimesh
    texture_array : ndarray, shape (n_vertices,)

    Returns
    -------
    ndarray, shape (n_faces, 3)
    """
    warnings.warn(
        "triangle_gradient is deprecated and slow (Python loop over faces). "
        "Use gradient_fast instead.",
        DeprecationWarning, stacklevel=2,
    )
    vert = mesh.vertices
    poly = mesh.faces
    l_poly = len(poly)
    dicgrad = np.zeros([l_poly, 3])

    for i in range(l_poly):
        j = list(poly[i])
        eij = vert[j[1]] - vert[j[0]]
        eki = vert[j[0]] - vert[j[2]]
        ejk = vert[j[2]] - vert[j[1]]
        A = 0.5 * np.linalg.norm(np.cross(eij, ejk))
        N = 0.5 / A * np.cross(ejk, eki)
        dicgrad[i] = np.cross(
            0.5 * N / A,
            texture_array[j[0]] * ejk
            + texture_array[j[1]] * eki
            + texture_array[j[2]] * eij,
        )

    return dicgrad


# ------------------------------------------------------------------
def gradient(mesh, texture_array):
    """Compute per-vertex gradient by averaging over incident triangles.

    .. deprecated::
        Use :func:`gradient_fast` for the vectorised equivalent.

    Parameters
    ----------
    mesh : trimesh.Trimesh
    texture_array : ndarray, shape (n_vertices,)

    Returns
    -------
    ndarray, shape (n_vertices, 3)
    """
    warnings.warn(
        "gradient is deprecated and slow (Python loop over faces). "
        "Use gradient_fast instead.",
        DeprecationWarning, stacklevel=2,
    )
    vert = mesh.vertices
    l_vert = len(vert)
    poly = mesh.faces
    l_poly = len(poly)

    dicgrad = {i: np.zeros(4) for i in range(l_vert)}
    gradient_vector = np.zeros((l_vert, 3))

    for i in range(l_poly):
        j = list(poly[i])
        eij = vert[j[1]] - vert[j[0]]
        eki = vert[j[0]] - vert[j[2]]
        ejk = vert[j[2]] - vert[j[1]]
        A = 0.5 * np.linalg.norm(np.cross(eij, ejk))
        N = 0.5 / A * np.cross(ejk, eki)
        g = np.zeros(4)
        g[:3] = np.cross(
            0.5 * N / A,
            texture_array[j[0]] * ejk
            + texture_array[j[1]] * eki
            + texture_array[j[2]] * eij,
        )
        g[3] = 1.0
        for jj in j:
            dicgrad[jj] += g

    for i in range(l_vert):
        gradient_vector[i] = dicgrad[i][:3] / dicgrad[i][3]

    return gradient_vector


# ------------------------------------------------------------------
def norm_gradient(mesh, texture_array):
    """Compute the L2 norm of the per-vertex gradient.

    Uses :func:`gradient_fast` internally.

    Parameters
    ----------
    mesh : trimesh.Trimesh
    texture_array : ndarray, shape (n_vertices,)

    Returns
    -------
    ndarray, shape (n_vertices,)
    """
    grad = gradient_fast(mesh, texture_array)
    return np.linalg.norm(grad, axis=1)
