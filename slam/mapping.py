"""
Surface-to-surface and surface-to-plane mappings.

Functions
---------
spherical_mapping         : map a topologically spherical mesh
onto the unit sphere
disk_conformal_mapping    : conformally map a disk-topology mesh
onto a planar disk
moebius_transformation    : Möbius (fractional-linear) transformation
 of a planar mesh
stereo_projection         : stereographic projection from sphere to plane
inverse_stereo_projection : inverse stereographic projection
 from plane to sphere
"""

import warnings

import numpy as np
import trimesh
from scipy.sparse.linalg import lgmres

import slam.differential_geometry as sdg
import slam.distortion as sdst
import slam.topology as stop


# error tolerance for the lgmres solver
SOLVER_TOL = 1e-6

#: Valid mapping types accepted by :func:`spherical_mapping`
_VALID_MAPPING_TYPES = frozenset(
    {"laplacian_eigenvectors", "conformal", "authalic", "combined"}
)


def _normalise_rows(v):
    """Normalise the rows of *v* to unit length.

    Parameters
    ----------
    v : ndarray, shape (n, k)

    Returns
    -------
    ndarray, shape (n, k)
    """
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    return v / norms


def spherical_mapping(
    mesh,
    mapping_type="laplacian_eigenvectors",
    dt=0.01,
    nb_it=10,
    authalic_w=1,
    conformal_w=1,
):
    """Estimate a mapping between a 3-D watertight
    triangular mesh and a sphere.

    The initial sphere is derived from the first three Laplacian eigenvectors
    of the input mesh.  Optionally a gradient-descent refinement step is
    applied to minimise an energy combining conformal and/or authalic terms.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Input topologically-spherical triangular mesh.
    mapping_type : str
        Mapping method.  One of:

        * ``'laplacian_eigenvectors'`` – initial sphere from eigenvectors only
          (no refinement).
        * ``'conformal'`` – refine with conformal (cotangent) energy.
        * ``'authalic'`` – refine with authalic energy.
        * ``'combined'`` – refine with a weighted sum of conformal and authalic
          energies.

    dt : float
        Gradient-descent step size.
    nb_it : int
        Number of gradient-descent iterations.
    authalic_w : float
        Weight of the authalic term for ``mapping_type='combined'``.
    conformal_w : float
        Weight of the conformal term for ``mapping_type='combined'``.

    Returns
    -------
    sphere : trimesh.Trimesh
        Spherical representation of *mesh* (same face/vertex indexing).
    evol : list of [float, float, float]
        Distortion history sampled every 10 iterations
        (angle, area, edge-length total absolute differences).
        **Only returned when** ``mapping_type != 'laplacian_eigenvectors'``.
        For ``'laplacian_eigenvectors'`` only the mesh is returned.

    Raises
    ------
    ValueError
        If *mapping_type* is not one of the valid options.

    References
    ----------
    .. [1] J. Lefèvre and G. Auzias, "Spherical Parameterization for Genus
       Zero Surfaces Using Laplace-Beltrami Eigenfunctions," GSI 2015,
       https://doi.org/10.1007/978-3-319-25040-3_14.
    .. [2] M. Desbrun, M. Meyer, and P. Alliez, "Intrinsic parameterizations
       of surface meshes," Computer Graphics Forum 21(3), 2002,
       https://doi.org/10.1111/1467-8659.00580.
    .. [3] R. A. Yotter et al., "Algorithms to Improve the Reparameterization
       of Spherical Mappings of Brain Surface Meshes," J. Neuroimaging 21(2),
       2011, https://doi.org/10.1111/j.1552-6569.2010.00484.x.
    .. [4] I. Friedel, P. Schröder, and M. Desbrun, "Unconstrained Spherical
       Parameterization," J. Graphics GPU Game Tools 12(1), 2007.
    """
    if mapping_type not in _VALID_MAPPING_TYPES:
        raise ValueError(
            f"Unknown mapping_type {mapping_type!r}. "
            f"Must be one of {sorted(_VALID_MAPPING_TYPES)}."
        )

    # Initial sphere from first 3 Laplacian eigenvectors
    sph_vert = sdg.mesh_laplacian_eigenvectors(mesh, nb_vectors=3)
    sphere_vertices = _normalise_rows(sph_vert)

    if mapping_type == "laplacian_eigenvectors":
        return trimesh.Trimesh(
            faces=mesh.faces,
            vertices=sphere_vertices,
            metadata=mesh.metadata,
            process=False,
        )

    # Build Laplacian for refinement
    if mapping_type == "conformal":
        L, _ = sdg.compute_mesh_laplacian(mesh, lap_type="conformal")
    elif mapping_type == "authalic":
        L, _ = sdg.compute_mesh_laplacian(mesh, lap_type="authalic")
    else:  # combined
        Lconf, _ = sdg.compute_mesh_laplacian(mesh, lap_type="conformal")
        Laut, _ = sdg.compute_mesh_laplacian(mesh, lap_type="authalic")
        L = conformal_w * Lconf + authalic_w * Laut

    # Gradient-descent refinement
    evol = []
    for it in range(nb_it):
        sphere_vertices = sphere_vertices - dt * L.dot(sphere_vertices)
        sphere_vertices = _normalise_rows(sphere_vertices)
        if it % 10 == 0:
            sph = trimesh.Trimesh(
                faces=mesh.faces, vertices=sphere_vertices, process=False
            )
            angle_diff = sdst.angle_difference(sph, mesh)
            area_diff = sdst.area_difference(sph, mesh)
            edge_diff = sdst.edge_length_difference(sph, mesh)
            evol.append([
                np.sum(np.abs(angle_diff.flatten())),
                np.sum(np.abs(area_diff.flatten())),
                np.sum(np.abs(edge_diff.flatten())),
            ])

    return (
        trimesh.Trimesh(
            faces=mesh.faces,
            vertices=sphere_vertices,
            metadata=mesh.metadata,
            process=False,
        ),
        evol,
    )


def disk_conformal_mapping(
    mesh, lap_type="conformal", boundary=None, boundary_coords=None
):
    """Conformally map a disk-topology mesh onto a planar disk.

    Solves the Laplace equation with Dirichlet boundary conditions: boundary
    vertices are pinned to a circle, interior vertices are determined by the
    discrete harmonic map.

    References
    ----------
    U. Pinkall and K. Polthier, "Computing Discrete Minimal Surfaces and Their
    Conjugates," Experimental Mathematics, 1993.

    M. Desbrun, M. Meyer, and P. Alliez, "Intrinsic Parameterizations of
    Surface Meshes," Computer Graphics Forum 21(3), 2002,
    https://doi.org/10.1111/1467-8659.00580.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Input mesh with disk topology.
    lap_type : str
        Type of Laplacian
        (see :func:`~slam.differential_geometry.compute_mesh_weights`).
    boundary : array-like or None
        Indices of boundary vertices.  If None, computed automatically.
    boundary_coords : ndarray, shape (2, p) or None
        (x, y) coordinates for the boundary vertices on the unit circle.
        If None, boundary vertices are uniformly distributed on the circle.

    Returns
    -------
    trimesh.Trimesh
        Planar disk representation of *mesh* (z = 0).
    """
    if boundary is None:
        boundary_t = stop.mesh_boundary(mesh)
        boundary = boundary_t[0]
    boundary = np.array(boundary)

    if boundary_coords is None:
        p = boundary.size
        t = np.arange(0, 2 * np.pi, (2 * np.pi / p))
        boundary_coords = np.array([np.cos(t), np.sin(t)])

    L, _ = sdg.compute_mesh_laplacian(mesh, lap_type=lap_type)
    Nv = mesh.vertices.shape[0]

    # Pin boundary rows to identity
    for i in boundary:
        L[i, :] = 0
        L[i, i] = 1
    L = L.tocsr()

    Rx = np.zeros(Nv)
    Ry = np.zeros(Nv)
    Rx[boundary] = boundary_coords[0, :]
    Ry[boundary] = boundary_coords[1, :]

    x, info_x = lgmres(L, Rx, rtol=SOLVER_TOL)
    y, info_y = lgmres(L, Ry, rtol=SOLVER_TOL)

    if info_x != 0 or info_y != 0:
        warnings.warn(
            f"disk_conformal_mapping: lgmres solver did not converge "
            f"(info_x={info_x}, info_y={info_y}). "
            "Result may be inaccurate.",
            RuntimeWarning, stacklevel=2,
        )

    z = np.zeros(Nv)
    return trimesh.Trimesh(
        faces=mesh.faces,
        vertices=np.array([x, y, z]).T,
        metadata=mesh.metadata,
        process=False,
    )


def moebius_transformation(a, b, c, d, plane_mesh):
    """Apply a Möbius (fractional-linear) transformation to a planar mesh.

    The transformation is ``f(z) = (a z + b) / (c z + d)`` where z = x + iy.

    See https://en.wikipedia.org/wiki/M%C3%B6bius_transformation

    Parameters
    ----------
    a, b, c, d : complex
        Coefficients of the Möbius transformation.
        Must satisfy ``ad - bc ≠ 0``.
    plane_mesh : trimesh.Trimesh
        Planar mesh (z coordinate is preserved unchanged).

    Returns
    -------
    trimesh.Trimesh
        Transformed planar mesh.
    """
    z = plane_mesh.vertices[:, 0] + 1j * plane_mesh.vertices[:, 1]
    w = (a * z + b) / (c * z + d)
    transformed_vertices = np.column_stack([
        w.real, w.imag, plane_mesh.vertices[:, 2]
    ]).copy()
    return trimesh.Trimesh(
        vertices=transformed_vertices,
        faces=plane_mesh.faces.copy(),
        process=False,
    )


def stereo_projection(sphere_mesh, h=None, invert=True):
    """Stereographic projection from the unit sphere onto a horizontal plane.

    Projects from the north pole (0, 0, 1) onto the plane at height *h*.
    Division by ``1 - z`` is undefined at the north pole (z = 1); a
    RuntimeWarning is emitted and those vertices are set to NaN.

    Parameters
    ----------
    sphere_mesh : trimesh.Trimesh
        Spherical mesh (unit sphere, centre = 0, radius = 1).
    h : float or None
        Height (z-coordinate) of the projection plane.  Default is ``-1``.
    invert : bool
        If True, invert the face orientation of the output mesh (so that it
        faces upward, consistent with the sphere orientation convention).

    Returns
    -------
    trimesh.Trimesh
        Planar mesh with z = h.
    """
    if h is None:
        h = -1.0

    verts = sphere_mesh.vertices.copy()
    z = verts[:, 2]
    denom = 1.0 - z

    # Guard against north-pole singularity
    north_pole = np.abs(denom) < np.finfo(float).eps * 10
    if np.any(north_pole):
        warnings.warn(
            f"stereo_projection: {north_pole.sum()} vertex/vertices at the "
            "north pole (z≈1); projected coordinates set to NaN.",
            RuntimeWarning, stacklevel=2,
        )
        denom = np.where(north_pole, np.nan, denom)

    scale = (-h + 1.0) / denom
    new_verts = np.column_stack([
        verts[:, 0] * scale,
        verts[:, 1] * scale,
        np.full(len(verts), h),
    ])

    plane_mesh = trimesh.Trimesh(
        vertices=new_verts, faces=sphere_mesh.faces.copy(), process=False
    )
    if invert:
        plane_mesh.invert()
    return plane_mesh


def inverse_stereo_projection(plane_mesh, h=None, invert=True):
    """Inverse stereographic projection from a horizontal plane onto the unit
    sphere.

    Parameters
    ----------
    plane_mesh : trimesh.Trimesh
        Planar mesh.
    h : float or None
        Height (z-coordinate) of the input plane.  If None, taken from the
        z-coordinate of the first vertex.
    invert : bool
        If True, invert the face orientation of the input mesh before
        projecting (consistent with :func:`stereo_projection`).

    Returns
    -------
    trimesh.Trimesh
        Unit-sphere mesh.
    """
    if invert:
        plane_mesh.invert()

    verts = plane_mesh.vertices.copy()
    if h is None:
        h = verts[0, 2]

    x, y = verts[:, 0], verts[:, 1]
    denom = (1.0 - h) ** 2 + x ** 2 + y ** 2
    new_x = 2.0 * (1.0 - h) * x / denom
    new_y = 2.0 * (1.0 - h) * y / denom
    new_z = (-((1.0 - h) ** 2) + x ** 2 + y ** 2) / denom

    sphere_mesh = trimesh.Trimesh(
        vertices=np.column_stack([new_x, new_y, new_z]),
        faces=plane_mesh.faces.copy(),
        process=False,
    )
    return sphere_mesh
