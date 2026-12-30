"""
Spherical mesh resampling utilities.

The core use case is cross-subject texture interpolation via shared spherical
registrations: given a source and a target subject whose cortical meshes have
both been registered to a common sphere, the texture values measured on the
source subject can be resampled onto the target subject's mesh by nearest-
neighbour lookup on the sphere.

Functions
---------
normalize_sphere_coords
    Centre and normalise a spherical mesh to radius 1.
spherical_interpolation_nearest_neighbor
    For each target sphere vertex, find the index of the nearest source vertex.
texture_spherical_interpolation_nearest_neighbor
    Resample a scalar texture from a source sphere onto a target sphere.
"""

import numpy as np

#: Maximum allowed spread (max_norm − min_norm) for a mesh to be considered
#: spherical in :func:`normalize_sphere_coords`.
SPHERE_CHECK_TOL = 0.001


def normalize_sphere_coords(mesh, tol=SPHERE_CHECK_TOL, in_place=False):
    """Centre and normalise a supposed-spherical mesh to radius 1.

    Subtracts the mesh centre of mass from all vertices, then scales each
    vertex to unit length.  Raises :exc:`ValueError` if the vertex norms
    differ by more than *tol* (i.e. the mesh is not sufficiently spherical).

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Input mesh.  Its vertices are assumed to lie approximately on a sphere.
    tol : float, optional
        Maximum allowed spread ``max_norm − min_norm`` for the mesh to be
        considered spherical.  Default is :data:`SPHERE_CHECK_TOL` (0.001).
    in_place : bool, optional
        If True, modify *mesh* in place.  If False (default), operate on a
        copy of the mesh and leave the original unchanged.

    Returns
    -------
    trimesh.Trimesh
        Mesh with vertices normalised to the unit sphere.  When *in_place* is
        False this is a new mesh; when True it is the same object as *mesh*.

    Raises
    ------
    ValueError
        If ``max_norm − min_norm > tol``, meaning the vertices do not lie
        close enough to a sphere.
    """
    if not in_place:
        import trimesh
        mesh = trimesh.Trimesh(
            vertices=mesh.vertices.copy(),
            faces=mesh.faces.copy(),
            process=False,
        )

    mesh.vertices -= mesh.center_mass
    norms = np.linalg.norm(mesh.vertices, axis=1)
    spread = norms.max() - norms.min()
    if spread > tol:
        raise ValueError(
            f"normalize_sphere_coords: vertex norm spread {spread:.6f} "
            f"exceeds tolerance {tol:.6f}. "
            "The mesh may not be spherical."
        )

    radius = norms.max()
    if radius > 1.0 + tol:
        # Row-wise division: each vertex divided by its own norm
        mesh.vertices /= norms[:, np.newaxis]

    return mesh


def spherical_interpolation_nearest_neighbor(
    source_spherical_mesh,
    target_spherical_mesh,
    normalize_spheres=False,
    return_distance=False,
):
    """Find the nearest source vertex for each target vertex on the sphere.

    Uses the KD-tree built by trimesh (~100× faster than a brute-force loop).

    Parameters
    ----------
    source_spherical_mesh : trimesh.Trimesh
        Spherical mesh defining the source sampling grid.
    target_spherical_mesh : trimesh.Trimesh
        Spherical mesh whose vertices will be queried.
    normalize_spheres : bool, optional
        If True, centre and normalise both meshes to radius 1 before querying.
        Default False.
    return_distance : bool, optional
        If True, also return the Euclidean distance to the nearest source
        vertex for each target vertex.  Default False.

    Returns
    -------
    index : ndarray of int, shape (n_target_vertices,)
        Index of the nearest source vertex for each target vertex.
    distance : ndarray of float, shape (n_target_vertices,)
        Euclidean distance to the nearest source vertex.
        **Only returned when** ``return_distance=True``.
    """
    if normalize_spheres:
        target_spherical_mesh = normalize_sphere_coords(target_spherical_mesh)
        source_spherical_mesh = normalize_sphere_coords(source_spherical_mesh)

    distance, index = source_spherical_mesh.kdtree.query(
        target_spherical_mesh.vertices)

    if return_distance:
        return index, distance
    return index


def texture_spherical_interpolation_nearest_neighbor(
    source_spherical_mesh,
    target_spherical_mesh,
    texture_to_interpolate,
    normalize_spheres=False,
):
    """Resample a scalar texture from a source sphere onto a target sphere.

    For each vertex of *target_spherical_mesh*, the nearest vertex in
    *source_spherical_mesh* is found and its texture value is assigned.

    Parameters
    ----------
    source_spherical_mesh : trimesh.Trimesh
        Spherical mesh on which *texture_to_interpolate* is defined.
    target_spherical_mesh : trimesh.Trimesh
        Spherical mesh onto which the texture will be resampled.
    texture_to_interpolate : ndarray, shape (n_source_vertices,)
        or (n_source_vertices, k) Scalar (or multi-channel) texture
         defined on *source_spherical_mesh*.
    normalize_spheres : bool, optional
        If True, centre and normalise both meshes to radius 1.  Default False.

    Returns
    -------
    ndarray, shape (n_target_vertices,) or (n_target_vertices, k)
        Resampled texture on *target_spherical_mesh*.
    """
    index = spherical_interpolation_nearest_neighbor(
        source_spherical_mesh, target_spherical_mesh, normalize_spheres)
    return np.asarray(texture_to_interpolate)[index]
