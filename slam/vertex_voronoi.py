"""
Vertex Voronoi area computation for triangular meshes.

Reference
---------
Meyer, M., Desbrun, M., Schröder, P., & Barr, A. (2002).
Discrete differential-geometry operators for triangulated 2-manifolds.
*Visualization and Mathematics*, 1–26.
"""

import warnings

import numpy as np


def vertex_voronoi(mesh, verbose=False):
    """Compute the Voronoi area of each vertex of a triangular mesh.

    For an acute triangle the Voronoi area of a vertex is::

        A_vor = (1/8) * (cot(β) * |e_i|² + cot(γ) * |e_j|²)

    where β and γ are the angles opposite to the two edges incident to that
    vertex and |e|² is the squared edge length.  For obtuse triangles the
    standard mixed-area correction is applied (Meyer et al. 2002, §3.3):

    * Vertex at the obtuse angle   → face_area / 2
    * Other vertices               → face_area / 4

    The sum of all vertex Voronoi areas equals the total mesh surface area.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Triangular mesh.
    verbose : bool, optional
        If True, emit a :class:`UserWarning` with the percentage of obtuse
        faces.  Default is False.

    Returns
    -------
    area_Vor : ndarray, shape (n_vertices,)
        Voronoi area of each vertex.  Isolated vertices (not part of any face)
        receive area 0.
    """
    n_vertices = mesh.vertices.shape[0]
    n_faces = mesh.faces.shape[0]

    face_angles = mesh.face_angles          # (n_faces, 3)
    obt_angs = face_angles > np.pi / 2     # (n_faces, 3) bool
    obt_poly = obt_angs.any(axis=1)        # (n_faces,)   face is obtuse

    if verbose:
        pct = 100.0 * obt_poly.sum() / n_faces
        warnings.warn(
            f"vertex_voronoi: {pct:.2f} % of faces have an obtuse angle.",
            UserWarning, stacklevel=2,
        )

    # ------------------------------------------------------------------
    # Cotangents — guard against right-angle (π/2) and near-zero angles
    # ------------------------------------------------------------------
    eps = np.finfo(float).eps
    right_angle_mask = np.abs(face_angles - np.pi / 2) < 1e-10
    if np.any(right_angle_mask):
        warnings.warn(
            "vertex_voronoi: right-angle faces detected; "
            "cotangent clamped to avoid division by zero.",
            RuntimeWarning, stacklevel=2,
        )
    # Clamp angles away from 0 and π/2 before computing cot = cos/sin
    safe_angles = np.where(right_angle_mask, np.pi / 2 + 1e-10, face_angles)
    safe_angles = np.clip(safe_angles, eps, np.pi - eps)
    cot = np.cos(safe_angles) / np.sin(safe_angles)   # (n_faces, 3)

    # ------------------------------------------------------------------
    # Edge pairs and squared lengths — vectorised, no Python loop
    # ------------------------------------------------------------------
    # For face [v0, v1, v2] the three vertex-opposite pairs are:
    #   segment (v1,v2) is opposite v0
    #   segment (v0,v2) is opposite v1
    #   segment (v0,v1) is opposite v2
    # We need squared-edge lengths per face in the same order as the vertices.
    f = mesh.faces                           # (n_faces, 3)
    e01 = mesh.vertices[f[:, 1]] - mesh.vertices[f[:, 0]]  # edge v0→v1
    e02 = mesh.vertices[f[:, 2]] - mesh.vertices[f[:, 0]]  # edge v0→v2
    e12 = mesh.vertices[f[:, 2]] - mesh.vertices[f[:, 1]]  # edge v1→v2

    sq01 = (e01 ** 2).sum(axis=1)   # |v0v1|²
    sq02 = (e02 ** 2).sum(axis=1)   # |v0v2|²
    sq12 = (e12 ** 2).sum(axis=1)   # |v1v2|²

    # VorA_k = Voronoi contribution of vertex k in each acute face (before /8)
    # Using Meyer eq. (8):  A_mix = (1/8)(cot(β)|e_β|² + cot(γ)|e_γ|²)
    # where β and γ are the angles at the OTHER two vertices of the face.
    # Edges from v0: v0v1 (sq01, opposite angle at v2) and v0v2 (sq02, opp v1)
    # Edges from v1: v0v1 (sq01, opposite angle at v2) and v1v2 (sq12, opp v0)
    # Edges from v2: v0v2 (sq02, opposite angle at v1) and v1v2 (sq12, opp v0)
    VorA0 = sq01 * cot[:, 2] + sq02 * cot[:, 1]   # edges incident to v0
    VorA1 = sq01 * cot[:, 2] + sq12 * cot[:, 0]   # edges incident to v1
    VorA2 = sq02 * cot[:, 1] + sq12 * cot[:, 0]   # edges incident to v2

    # Flatten: (n_faces*3,) arrays interleaved as [v0,v1,v2, v0,v1,v2, ...]
    VorA = np.column_stack([VorA0, VorA1, VorA2]).ravel()
    face_flat = f.ravel()                           # (n_faces*3,)
    area_face_df = np.repeat(mesh.area_faces, 3)   # (n_faces*3,)
    obt_poly_df = np.repeat(obt_poly, 3)           # (n_faces*3,)
    obt_angs_flat = obt_angs.ravel()               # (n_faces*3,)

    # ------------------------------------------------------------------
    # Three cases:
    #   (acute face)              → VorA / 8
    #   (obtuse face, acute vert) → face_area / 4
    #   (obtuse face, obtuse vert)→ face_area / 2
    # ------------------------------------------------------------------
    area_Vor = np.zeros(n_vertices, dtype=np.float64)

    # Case 1: acute face
    mask_acute = ~obt_poly_df
    np.add.at(area_Vor, face_flat[mask_acute], VorA[mask_acute] / 8.0)

    # Case 2: obtuse face, vertex is at an acute angle of that face
    mask_obt_acute_vert = obt_poly_df & ~obt_angs_flat
    np.add.at(area_Vor, face_flat[mask_obt_acute_vert],
              area_face_df[mask_obt_acute_vert] / 4.0)

    # Case 3: obtuse face, vertex is at the obtuse angle
    mask_obt_obt_vert = obt_poly_df & obt_angs_flat
    np.add.at(area_Vor, face_flat[mask_obt_obt_vert],
              area_face_df[mask_obt_obt_vert] / 2.0)

    return area_Vor
