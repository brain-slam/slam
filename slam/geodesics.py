"""
Geodesic distance computation on triangular meshes.

Two complementary approaches are provided:

* **Graph geodesic** (:func:`shortest_path`) – shortest path along mesh edges
  using Dijkstra's algorithm (NetworkX).  Fast for single source–target queries
  and returns the actual vertex path, but underestimates the true surface
  geodesic because it is constrained to edges.

* **Heat-method geodesic** (:func:`compute_gdist`,
  :class:`MeshGeodesicSolver`) – approximate geodesic distance on the
  piecewise-linear surface using the heat method (Crane et al. 2013),
  implemented by the ``potpourri3d`` library.  The solver factorises the mesh
  Laplacian once at build time; subsequent per-source queries are very fast
  (milliseconds), making it ideal for repeated queries on the same mesh.
  Accuracy is typically within 1–3 % of the exact geodesic (error decreases
  with mesh resolution).

* **Local sparse geodesic matrix** (:func:`local_gdist_matrix`) – approximate
  geodesic distances for all vertex pairs within a maximum distance, computed
  by running one heat-method solve per vertex and thresholding.  The result
  is symmetrised and accurate to within ~1–5 % of the exact geodesic.

References
----------
Crane, K., Weischedel, C., & Wardetzky, M. (2013). Geodesics in heat: A new
approach to computing distance based on heat flow.
*ACM Transactions on Graphics*, 32(5), 152.
https://doi.org/10.1145/2516971.2516977
"""

import numpy as np
import networkx as nx
import potpourri3d as pp3d
import scipy.sparse


class MeshGeodesicSolver:
    """Geodesic distance solver based on the heat method (potpourri3d).

    Factorises the mesh Laplacian once at construction time.  Subsequent
    calls to :meth:`compute_distance` or :meth:`compute_distance_multisource`
    are very fast (a linear solve), making this class efficient for repeated
    queries on the same mesh.

    Parameters
    ----------
    mesh : trimesh.Trimesh
    t_coef : float, optional
        Time-step coefficient for the heat diffusion (default 1.0).
        Larger values give smoother but potentially less accurate results.
    use_robust : bool, optional
        Use the robust version of the heat method (default True).

    Examples
    --------
    >>> solver = MeshGeodesicSolver(mesh)
    >>> d = solver.compute_distance(0)          # from vertex 0
    >>> d_multi = solver.compute_distance_multisource([0, 100, 500])
    """

    def __init__(self, mesh, t_coef=1.0, use_robust=True):
        V = mesh.vertices.astype(np.float64)
        F = mesh.faces.astype(np.int32)
        self._solver = pp3d.MeshHeatMethodDistanceSolver(
            V, F, t_coef=t_coef, use_robust=use_robust)

    def compute_distance(self, source_idx):
        """Compute geodesic distances from a single source vertex.

        Parameters
        ----------
        source_idx : int
            Index of the source vertex.

        Returns
        -------
        ndarray, shape (n_vertices,)
            Geodesic distance from *source_idx* to every vertex.
        """
        return self._solver.compute_distance(int(source_idx))

    def compute_distance_multisource(self, source_indices):
        """Compute geodesic distances from multiple source vertices.

        Each vertex receives the distance to its nearest source.

        Parameters
        ----------
        source_indices : array-like of int

        Returns
        -------
        ndarray, shape (n_vertices,)
        """
        return self._solver.compute_distance_multisource(
            [int(i) for i in source_indices])


def compute_gdist(mesh, source_id, target_id=None):
    """Compute geodesic distances on a mesh surface using the heat method.

    Uses ``potpourri3d`` (:class:`MeshGeodesicSolver`) internally.  The
    solver is built fresh for each call; for repeated queries on the same
    mesh, construct a :class:`MeshGeodesicSolver` directly to amortise the
    build cost.

    Accuracy is typically within 1–3 % of the exact geodesic distance (the
    error decreases with mesh resolution).  For exact geodesics use the
    ``gdist`` library directly (not a dependency of SLAM).

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Input triangular mesh.
    source_id : int or array-like of int
        Source vertex index or indices.
    target_id : int or array-like of int or None
        Target vertex index or indices.  If None, distances to **all**
        vertices are returned.

    Returns
    -------
    distances : ndarray, shape (n_targets,)
        Geodesic distances from the nearest source to each target vertex,
        in the same units as the mesh vertex coordinates.
    """
    solver = MeshGeodesicSolver(mesh)

    source_indices = np.atleast_1d(source_id).tolist()
    if len(source_indices) == 1:
        d = solver.compute_distance(source_indices[0])
    else:
        d = solver.compute_distance_multisource(source_indices)

    if target_id is not None:
        target_indices = np.atleast_1d(target_id)
        return d[target_indices]
    return d


def local_gdist_matrix(mesh, max_geodist, over_threshold=1.05):
    """Compute the sparse geodesic-distance matrix for all vertex pairs within
    a maximum distance, using the heat method (potpourri3d).

    For every vertex, geodesic distances to all other vertices are computed
    via :class:`MeshGeodesicSolver`.  Pairs whose distance exceeds
    *max_geodist* are discarded.  The resulting matrix is symmetrised by
    averaging ``(D + D.T) / 2`` and re-thresholding, so the output is
    guaranteed to be symmetric.

    Accuracy is typically within 1–5 % of the exact geodesic distance (the
    error decreases with mesh resolution and with smaller *max_geodist*
    relative to the mesh's mean edge length).

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Input triangular mesh.
    max_geodist : float
        Maximum geodesic distance (same units as mesh vertex coordinates).
        Pairs beyond this distance have no entry in the output.
    over_threshold : float, optional
        Internal threshold multiplier (default 1.05).  Distances up to
        ``max_geodist * over_threshold`` are initially kept before
        symmetrisation and re-thresholding, reducing the number of pairs
        missed due to heat-method over-estimation near the cutoff boundary.

    Returns
    -------
    scipy.sparse.csc_matrix
        Sparse symmetric matrix of shape ``(n_vertices, n_vertices)``.
        Entry ``[i, j]`` is the approximate geodesic distance from vertex *i*
        to vertex *j*; pairs beyond *max_geodist* have no entry (implicit 0).

    Notes
    -----
    The heat method is not perfectly symmetric (``d(i, j) ≠ d(j, i)``
    numerically), hence the symmetrisation step.  Time complexity is
    O(n · t_solve) where t_solve is the per-query solve time of
    :class:`MeshGeodesicSolver`.
    """
    n = mesh.vertices.shape[0]
    solver = MeshGeodesicSolver(mesh)
    idx = np.arange(n)
    thresh = max_geodist * over_threshold

    row_list, col_list, val_list = [], [], []
    for i in range(n):
        d = solver.compute_distance(i)
        d[i] = 0.0                              # zero self-distance
        mask = (d > 0) & (d <= thresh)
        j = idx[mask]
        if len(j):
            row_list.append(np.full(len(j), i, dtype=np.int32))
            col_list.append(j.astype(np.int32))
            val_list.append(d[mask].astype(np.float64))

    G = scipy.sparse.coo_matrix(
        (np.concatenate(val_list),
         (np.concatenate(row_list), np.concatenate(col_list))),
        shape=(n, n),
    ).tocsr()

    # Symmetrise: average (G + G^T) / 2 for entries present in both
    G_sym = (G + G.T) / 2.0

    # Re-threshold: drop entries that exceeded max_geodist after averaging
    G_sym = G_sym.tocsr()
    G_sym.data[G_sym.data > max_geodist] = 0.0
    G_sym.eliminate_zeros()

    return G_sym.tocsc()


def shortest_path(mesh, start_idx, end_idx):
    """Return the shortest path between two vertices along mesh edges.

    Uses Dijkstra's algorithm (via NetworkX) on the weighted mesh-edge graph,
    where edge weights are the Euclidean edge lengths.  The result is the
    shortest *graph* path, which follows mesh edges and therefore
    underestimates the true surface geodesic distance.

    Parameters
    ----------
    mesh : trimesh.Trimesh
    start_idx : int
        Index of the source vertex.
    end_idx : int
        Index of the target vertex.

    Returns
    -------
    path : list of int
        Ordered list of vertex indices from *start_idx* to *end_idx*.
    """
    edges = mesh.edges_unique
    length = mesh.edges_unique_length

    ga = nx.from_edgelist(
        (int(e[0]), int(e[1]), {"length": float(L)})
        for e, L in zip(edges, length)
    )
    return nx.shortest_path(ga, source=start_idx, target=end_idx,
                            weight="length")
