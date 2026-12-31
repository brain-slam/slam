"""
Principal curvature estimation for triangular surface meshes.

Two independent methods are provided:

Rusinkiewicz method (default, via :func:`curvatures_and_derivatives`)
    Estimates the second fundamental form at each vertex by accumulating
    per-face curvature tensors weighted by Voronoi corner areas, then
    diagonalises the per-vertex tensor with a Jacobi rotation.
    Reference: Rusinkiewicz, S. (2004). *Estimating curvatures and their
    derivatives on triangle meshes.* Proc. 3DPVT, pp. 486–493.

Quadric-fit method (via :func:`curvature_fit`)
    Fits a local quadric surface to the k-ring neighbourhood of each
    vertex and extracts K1, K2 from the resulting curvature tensor.
    Reference: Petitjean, S. (2002). *A survey of methods for recovering
    quadrics in triangle meshes.* ACM Computing Surveys 34(2), 211–262.

Decompose the principal curvatures of a mesh in ShapeIndex
and curvedness. Implementation based on:
    Jan J. Koenderink & Andrea J. van Doorn, "Surface
    shape and curvature scales", Image and Vision Computing,
    Volume 10, Issue 8, October 1992, pp. 557-564.
Derived quantities
------------------
:func:`decompose_curvature`
    Shape index and curvedness from K1 / K2
    (Koenderink & van Doorn, 1992).
:func:`curvedness_shapeIndex`
    Convenience wrapper returning both in one call.
"""

import warnings
import numpy as np
from trimesh import util as tut

# from trimesh.geometry import mean_vertex_normals
import slam.topology as stop


def norm(vector):
    return np.sqrt(np.sum(vector**2))


def curvature_fit(mesh, tol=1e-12, neighbour_size=2):
    """
    Computation of the two principal curvatures based on:
    Petitjean, A survey of methods for recovering quadrics
    in triangle meshes, ACM Computing Surveys, 2002

    :param mesh:
    :param tol:
    :param neighbour_size: size of the k-ring neighbourhood used for the
        local quadric fit. Must be <= 10 (limit of k_ring_neighborhood).
        Default is 2.
    :return:
    """
    N = mesh.vertices.shape[0]
    # vertex_normals = mean_vertex_normals(N,
    # faces=mesh.faces, face_normals = mesh.face_normals)
    # vertex_normals, Avertex, Acorner, up, vp =
    # calcvertex_normals(mesh, mesh.face_normals)
    vertex_normals = mesh.vertex_normals

    curvature = np.zeros((N, 2))
    directions = np.zeros((N, 3, 2))

    adjacency_matrix = stop.adjacency_matrix(mesh)

    for i in range(N):
        # Fix 1: removed leftover debug print (if i == 175: print("Debug"))

        # Definition of local basis
        point = np.reshape(mesh.vertices[i, :], (3, 1))
        normal = vertex_normals[i, :].transpose()
        normal = normal / norm(normal)
        normal = np.reshape(normal, (3, 1))
        vec1, vec2 = determine_local_basis(normal, tol)
        # rotation_matrix = np.concatenate((vec1.transpose(),
        #                                  np.reshape(vec2, (1, 3)),
        #                                  normal.transpose()))
        rotation_matrix = np.concatenate(
            (vec1, vec2, normal), axis=1).transpose()

        # neighbours
        neigh = stop.k_ring_neighborhood(
            mesh, index=i, k=neighbour_size, adja=adjacency_matrix
        )
        # Fix 2: include the central vertex (ring value = k+1) in the local
        # quadric fit. The original filter `neigh <= neighbour_size` dropped it
        # because k_ring_neighborhood assigns it the value k+1. Including it
        # improves conditioning of the pseudoinverse, especially at boundary
        # vertices or vertices with few neighbours.
        neigh = (neigh <= neighbour_size + 1).nonzero()[0]
        neigh_len = len(neigh)
        vertices_neigh = mesh.vertices[neigh, :].transpose()
        # translation, origin at point
        vertices_neigh = vertices_neigh - np.repeat(point, neigh_len, axis=1)
        rotated_vertices_neigh = np.matmul(rotation_matrix, vertices_neigh)

        # Parametric model
        X = np.reshape(rotated_vertices_neigh[0, :], (neigh_len, 1))
        Y = np.reshape(rotated_vertices_neigh[1, :], (neigh_len, 1))
        Z = np.reshape(rotated_vertices_neigh[2, :], (neigh_len, 1))
        XY = np.concatenate((X**2, X * Y, Y**2), axis=1)
        parameters = np.matmul(np.linalg.pinv(XY), Z)
        # parameters = np.linalg.lstsq(XY,Z)

        # Curvature tensor
        tensor = np.array(
            [
                [parameters[0, 0], parameters[1, 0] / 2],
                [parameters[1, 0] / 2, parameters[2, 0]],
            ]
        )
        # Fix 5: use eigh instead of eig for the symmetric curvature tensor.
        # eigh guarantees real eigenvalues (eig can return complex values for
        # near-singular tensors, silently truncating the imaginary part on
        # assignment to a float64 array), is faster, and returns eigenvalues
        # already sorted in ascending order — making the sort below redundant.
        eigval, eigvec = np.linalg.eigh(tensor)
        curvature[i, 0] = 2 * eigval[0]
        curvature[i, 1] = 2 * eigval[1]
        directions[i, :, 0] = np.matmul(
            rotation_matrix[0:2, :].transpose(), eigvec[:, 0]
        ).transpose()
        directions[i, :, 1] = np.matmul(
            rotation_matrix[0:2, :].transpose(), eigvec[:, 1]
        ).transpose()

    # Sort — eigh already returns eigenvalues ascending, so this is a no-op
    # in practice, but kept for safety in case the solver changes.
    indices = np.argsort(curvature, axis=1)
    curvature = np.sort(curvature, axis=1)
    indices = np.expand_dims(indices, axis=1)
    directions = np.take_along_axis(directions, indices, axis=2)

    return curvature, directions


def determine_local_basis(normal, tol):
    """Compute an orthonormal basis of a 2d plane defined by its normal.

    A test vector (1,0,0) is first projected on the 2d plane.
    The normalized projection vec1 constituting the first vector of the basis.
    The second vector vec2 is obtained using cross product.

    :param normal: unitary normal vector to the plan
    :type normal: (3,1) ndarray
    :param tol: minimal norm value
    :type: np.float64
    :return:  vec1, vec2 two orthonormal vectors generating the plan
    :rtype: (2,) tuple of ndarray each of size (3,1)
    """
    # (3,3) projection matrix on the tangent plane
    proj_matrix = np.identity(3) - np.matmul(normal, normal.transpose())
    # project (1,0,0) orthogonaly on the plane
    vec1 = np.matmul(proj_matrix, np.array([[1], [0], [0]]))
    # vec1 vanishes if the normal is close to (1,0,0)
    if np.abs(norm(vec1)) < tol:
        vec1 = np.matmul(proj_matrix, np.array([[0], [1], [0]]))
    vec1 = vec1 / norm(vec1)
    vec2 = np.cross(normal[:, 0], vec1[:, 0])
    vec2 = vec2 / norm(vec2)
    vec2 = np.reshape(vec2, (3, 1))
    return vec1, vec2


def project_curvature_tensor(uf, vf, nf, old_ku, old_kuv, old_kv, up, vp):
    """
    performs a projection of the tensor variables to the vertex
    coordinate system
    :param uf:face coordinates system
    :param vf:face coordinates system
    :param nf:face normal
    :param old_ku:face curvature tensor variables
    :param old_kuv:face curvature tensor variables
    :param old_kv:face curvature tensor variables
    :param up:vertex cordinate system
    :param vp:vertex cordinate system
    :return:
    new_ku,new_kuv,new_kv : vertex curvature tensor coordinates
    The tensor : [[new_ku, new_kuv], [new_kuv, new_kv]]
    """

    r_new_u, r_new_v = rotate_coordinate_system(up, vp, nf)
    OldTensor = np.array([[old_ku, old_kuv], [old_kuv, old_kv]])
    u1, v1 = np.dot(r_new_u, uf), np.dot(r_new_u, vf)
    u2, v2 = np.dot(r_new_v, uf), np.dot(r_new_v, vf)

    new_ku = (u1 * (OldTensor[0, 0] * u1 + OldTensor[0, 1] * v1)
              + v1 * (OldTensor[1, 0] * u1 + OldTensor[1, 1] * v1))
    new_kuv = (u1 * (OldTensor[0, 0] * u2 + OldTensor[0, 1] * v2)
               + v1 * (OldTensor[1, 0] * u2 + OldTensor[1, 1] * v2))
    new_kv = (u2 * (OldTensor[0, 0] * u2 + OldTensor[0, 1] * v2)
              + v2 * (OldTensor[1, 0] * u2 + OldTensor[1, 1] * v2))

    return new_ku, new_kuv, new_kv


def compute_curvature(FV, VertexNormals, FaceNormals,
                      Avertex, Acorner, up, vp):
    """
    Compute per-face second fundamental form tensors and accumulate them
    onto vertices using Voronoi corner-area weights (Rusinkiewicz 2004).

    Fully vectorised: the per-face least-squares solve and the per-vertex
    accumulation both use NumPy batch operations instead of Python loops.

    :param FV: face-vertex mesh (trimesh.Trimesh)
    :param VertexNormals: (N, 3) unit vertex normals
    :param FaceNormals: (F, 3) unit face normals
    :param Avertex: (N, 1) voronoi area per vertex
    :param Acorner: (F, 3) voronoi corner area per face corner
    :param up: (N, 3) initial vertex tangent frame vector
    :param vp: (N, 3) initial vertex tangent frame vector
    :return: FaceSFM (F,2,2), VertexSFM (N,2,2), wfp (F,3)
    """
    print("Calculating curvature tensors ... Please wait")

    nf = FV.faces.shape[0]
    nv = FV.vertices.shape[0]
    f0, f1, f2 = FV.faces[:, 0], FV.faces[:, 1], FV.faces[:, 2]

    # Edge vectors (F, 3)
    e0 = FV.vertices[f2] - FV.vertices[f1]
    e1 = FV.vertices[f0] - FV.vertices[f2]
    e2 = FV.vertices[f1] - FV.vertices[f0]

    # Face tangent frame: t = normalised e0, B = nf × t (normalised)
    t = tut.unitize(e0)                           # (F, 3)
    B = np.cross(FaceNormals, t)
    B = tut.unitize(B)                            # (F, 3)

    # Voronoi weights wfp (F, 3)
    # Avertex is (N, 1); index by face vertex and squeeze to (F,)
    Av0 = Avertex[f0, 0]
    Av1 = Avertex[f1, 0]
    Av2 = Avertex[f2, 0]
    wfp = np.stack([
        Acorner[:, 0] / np.maximum(Av0, 1e-30),
        Acorner[:, 1] / np.maximum(Av1, 1e-30),
        Acorner[:, 2] / np.maximum(Av2, 1e-30),
    ], axis=1)                                    # (F, 3)

    # Normal differences at face vertices (F, 3)
    # dn0 = Vn[f2] - Vn[f1], etc.  (matches the original per-face order)
    dn0 = VertexNormals[f2] - VertexNormals[f1]
    dn1 = VertexNormals[f0] - VertexNormals[f2]
    dn2 = VertexNormals[f1] - VertexNormals[f0]

    # Row-wise dot products: (a * b).sum(axis=1) replaces inner1d
    def _dot(a, b):
        return (a * b).sum(axis=1)

    # Build RHS b for all faces at once: shape (F, 6)
    rhs = np.stack([
        _dot(dn0, t), _dot(dn0, B),
        _dot(dn1, t), _dot(dn1, B),
        _dot(dn2, t), _dot(dn2, B),
    ], axis=1)                                    # (F, 6)

    # Build LHS A for all faces at once: shape (F, 6, 3)
    e0t = _dot(e0, t)
    e0B = _dot(e0, B)
    e1t = _dot(e1, t)
    e1B = _dot(e1, B)
    e2t = _dot(e2, t)
    e2B = _dot(e2, B)
    zeros = np.zeros(nf)

    # Each row of A: [e·t, e·B, 0] or [0, e·t, e·B]
    A_all = np.stack([
        np.stack([e0t, e0B, zeros], axis=1),
        np.stack([zeros, e0t, e0B], axis=1),
        np.stack([e1t, e1B, zeros], axis=1),
        np.stack([zeros, e1t, e1B], axis=1),
        np.stack([e2t, e2B, zeros], axis=1),
        np.stack([zeros, e2t, e2B], axis=1),
    ], axis=1)                                    # (F, 6, 3)

    # Batch least-squares via normal equations: x = pinv(A) @ b
    # np.linalg.pinv on a 3-D array is supported since NumPy 1.14
    # and handles the (F, 6, 3) → (F, 3, 6) pinv correctly.
    Apinv = np.linalg.pinv(A_all)                # (F, 3, 6)
    X = np.matmul(Apinv, rhs[:, :, np.newaxis])  # (F, 3, 1)
    X = X[:, :, 0]           # (F, 3): [ku, kuv, kv] per face

    # Store FaceSFM
    FaceSFM = np.zeros((nf, 2, 2))
    FaceSFM[:, 0, 0] = X[:, 0]
    FaceSFM[:, 0, 1] = X[:, 1]
    FaceSFM[:, 1, 0] = X[:, 1]
    FaceSFM[:, 1, 1] = X[:, 2]

    # Accumulate onto vertices via ProjectCurvatureTensor
    # This inner loop over (nf × 3 vertices) is unavoidable because
    # rotate_coordinate_system acts on individual vertex frames, but
    # we batch over faces rather than calling per-face functions.
    VertexSFM = np.zeros((nv, 2, 2))

    for j, fv in enumerate([f0, f1, f2]):
        # Rotate the per-vertex frame (up[v], vp[v]) into the face plane
        up_v = up[fv]        # (F, 3)
        vp_v = vp[fv]        # (F, 3)
        nf_v = FaceNormals   # (F, 3)

        # Vectorised rotate_coordinate_system
        nrp = np.cross(up_v, vp_v)
        nrp_norm = np.linalg.norm(nrp, axis=1, keepdims=True)
        nrp = nrp / np.maximum(nrp_norm, 1e-30)

        ndot = (_dot(nf_v, nrp))[:, np.newaxis]   # (F, 1)

        # ndot <= -1: flip; otherwise apply dperp correction
        flip = (ndot <= -1).ravel()
        perp = nf_v - ndot * nrp
        dperp = (nrp + nf_v) / np.maximum(1.0 + ndot, 1e-30)

        r_new_u = up_v - dperp * _dot(perp, up_v)[:, np.newaxis]
        r_new_v = vp_v - dperp * _dot(perp, vp_v)[:, np.newaxis]
        r_new_u[flip] = -up_v[flip]
        r_new_v[flip] = -vp_v[flip]

        # Vectorised ProjectCurvatureTensor
        u1 = _dot(r_new_u, t)
        v1 = _dot(r_new_u, B)
        u2 = _dot(r_new_v, t)
        v2 = _dot(r_new_v, B)

        ku = X[:, 0]
        kuv = X[:, 1]
        kv = X[:, 2]
        new_ku = u1*(u1*ku + v1*kuv) + v1*(u1*kuv + v1*kv)
        new_kuv = u1*(u2*ku + v2*kuv) + v1*(u2*kuv + v2*kv)
        new_kv = u2*(u2*ku + v2*kuv) + v2*(u2*kuv + v2*kv)

        w = wfp[:, j]   # (F,)
        contrib = np.stack([
            np.stack([w * new_ku,  w * new_kuv], axis=1),
            np.stack([w * new_kuv, w * new_kv], axis=1),
        ], axis=1)       # (F, 2, 2)

        np.add.at(VertexSFM, fv, contrib)

    print("Finished Calculating curvature tensors")
    return FaceSFM, VertexSFM, wfp


def curvatures_and_derivatives(mesh):
    (VertexNormals, Avertex, Acorner, up, vp) = calcvertex_normals(
        mesh, mesh.face_normals
    )
    (FaceSFM, VertexSFM, wfp) = compute_curvature(
        mesh, VertexNormals, mesh.face_normals, Avertex, Acorner, up, vp
    )
    [PrincipalCurvature, PrincipalDi1, PrincipalDi2] = principal_curvatures(
        mesh, VertexSFM, up, vp
    )
    return PrincipalCurvature, PrincipalDi1, PrincipalDi2


# def calcfacenormals(FV):
#     """
#     Calculates face normals
#     :param FV: face vertex data structure containing a list of vertices and a
#     list of faces
#     :return:
#     Face normals : matrix that contains each faces' normal
#     (dim = number of faces * 3 )
#     """
#
#     "Get all edge vectors"
#     e0 = FV.vertices[FV.faces[:, 2], :] - FV.vertices[FV.faces[:, 1], :]
#     e1 = FV.vertices[FV.faces[:, 0], :] - FV.vertices[FV.faces[:, 2], :]
#
#     "Calculate and return normal of face"
#     return normr(np.cross(e0, e1))


# def normr(X):
#     """
#     Returns a matrix with the same size where each row normalized to a
#     vector length of 1
#     :param X:
#     :return:
#     """
#
#     if len(np.shape(X)) == 1:
#         return X / np.abs(X)
#     else:
#         a = np.shape(X)[1]
#         b = np.shape(X)[0]
#         return np.dot(np.reshape(np.transpose(
#             np.sqrt(1 / somme_colonnes(np.transpose(X ** 2)))), (b, 1)),
#             np.ones((1, a))) * X


def calcvertex_normals(FV, N):
    """
    CalcVertexNormals calculates the normals and voronoi areas at each vertex.

    Fully vectorised: no Python loops over faces or vertices.

    INPUT:
    FV - triangle mesh in face vertex structure
    N - face normals (unit normals, shape (F, 3))
    OUTPUT -
    VertexNormals - [Nv X 3] matrix of normals at each vertex
    Avertex - [NvX1] voronoi area at each vertex
    Acorner - [NfX3] slice of the voronoi area at each face corner
    up, vp  - [NvX3] initial vertex coordinate frame vectors
    """

    print("Calculating vertex normals .... Please wait")

    nv = FV.vertices.shape[0]
    nf = FV.faces.shape[0]
    f0, f1, f2 = FV.faces[:, 0], FV.faces[:, 1], FV.faces[:, 2]

    # Edge vectors (F, 3)
    e0 = FV.vertices[f2] - FV.vertices[f1]
    e1 = FV.vertices[f0] - FV.vertices[f2]
    e2 = FV.vertices[f1] - FV.vertices[f0]

    # Normalised edge vectors
    e0_norm = tut.unitize(e0)
    e1_norm = tut.unitize(e1)
    e2_norm = tut.unitize(e2)

    # Squared edge lengths (F,)
    de0_sq = (e0 * e0).sum(axis=1)
    de1_sq = (e1 * e1).sum(axis=1)
    de2_sq = (e2 * e2).sum(axis=1)
    de0 = np.sqrt(de0_sq)
    de1 = np.sqrt(de1_sq)
    de2 = np.sqrt(de2_sq)

    # l2: (F, 3) — squared edge lengths per face
    l2 = np.stack([de0_sq, de1_sq, de2_sq], axis=1)

    # ew: (F, 3) — used to identify obtuse/right/acute triangles
    ew = np.stack([
        l2[:, 0] * (l2[:, 1] + l2[:, 2] - l2[:, 0]),
        l2[:, 1] * (l2[:, 2] + l2[:, 0] - l2[:, 1]),
        l2[:, 2] * (l2[:, 0] + l2[:, 1] - l2[:, 2]),
    ], axis=1)                    # shape (F, 3)

    # Face area via Heron's formula (F,)
    s = (de0 + de1 + de2) / 2
    Af = np.sqrt(np.maximum(s * (s - de0) * (s - de1) * (s - de2), 0.0))

    # ----------------------------------------------------------------
    # Vertex normals: weighted sum of face normals (Meyer et al. 2002)
    # weight for vertex k of face i = Af[i] / (de_a[i]^2 * de_b[i]^2)
    # where de_a, de_b are the two edges opposite to vertex k.
    # ----------------------------------------------------------------
    wfv0 = (Af / (de1_sq * de2_sq))[:, np.newaxis] * N   # (F, 3)
    wfv1 = (Af / (de0_sq * de2_sq))[:, np.newaxis] * N
    wfv2 = (Af / (de0_sq * de1_sq))[:, np.newaxis] * N

    VertexNormals = np.zeros((nv, 3))
    np.add.at(VertexNormals, f0, wfv0)
    np.add.at(VertexNormals, f1, wfv1)
    np.add.at(VertexNormals, f2, wfv2)
    VertexNormals = tut.unitize(VertexNormals)

    # ----------------------------------------------------------------
    # Voronoi corner areas (Meyer et al. 2002)
    # Acute case: vectorised formula for all faces at once.
    # Obtuse cases: overwrite rows where ew[:,k] <= 0.
    # ----------------------------------------------------------------
    Acorner = np.zeros((nf, 3))

    # Acute (default): all ew > 0
    ewsum = ew[:, 0] + ew[:, 1] + ew[:, 2]
    ewscale = 0.5 * Af / np.maximum(ewsum, 1e-30)
    Acorner[:, 0] = ewscale * (ew[:, 1] + ew[:, 2])
    Acorner[:, 1] = ewscale * (ew[:, 0] + ew[:, 2])
    Acorner[:, 2] = ewscale * (ew[:, 1] + ew[:, 0])

    # Precompute dot products needed for obtuse cases
    dot_e0_e2 = (e0 * e2).sum(axis=1)   # e0·e2
    dot_e0_e1 = (e0 * e1).sum(axis=1)   # e0·e1  (note e1 = -e1 in some refs)
    dot_e1_e0 = (e1 * e0).sum(axis=1)
    dot_e1_e2 = (e1 * e2).sum(axis=1)
    dot_e2_e1 = (e2 * e1).sum(axis=1)
    dot_e2_e0 = (e2 * e0).sum(axis=1)

    # Obtuse at vertex 0 (ew[:,0] <= 0)
    m0 = ew[:, 0] <= 0
    if m0.any():
        Acorner[m0, 1] = -0.25 * l2[m0, 2] * Af[m0] / dot_e0_e2[m0]
        Acorner[m0, 2] = -0.25 * l2[m0, 1] * Af[m0] / dot_e0_e1[m0]
        Acorner[m0, 0] = Af[m0] - Acorner[m0, 2] - Acorner[m0, 1]

    # Obtuse at vertex 1 (ew[:,1] <= 0, not already handled)
    m1 = (ew[:, 1] <= 0) & ~m0
    if m1.any():
        Acorner[m1, 2] = -0.25 * l2[m1, 0] * Af[m1] / dot_e1_e0[m1]
        Acorner[m1, 0] = -0.25 * l2[m1, 2] * Af[m1] / dot_e1_e2[m1]
        Acorner[m1, 1] = Af[m1] - Acorner[m1, 2] - Acorner[m1, 0]

    # Obtuse at vertex 2 (ew[:,2] <= 0, not already handled)
    m2 = (ew[:, 2] <= 0) & ~m0 & ~m1
    if m2.any():
        Acorner[m2, 0] = -0.25 * l2[m2, 1] * Af[m2] / dot_e2_e1[m2]
        Acorner[m2, 1] = -0.25 * l2[m2, 0] * Af[m2] / dot_e2_e0[m2]
        Acorner[m2, 2] = Af[m2] - Acorner[m2, 0] - Acorner[m2, 1]

    # Accumulate Avertex from Acorner
    Avertex = np.zeros((nv, 1))
    np.add.at(Avertex[:, 0], f0, Acorner[:, 0])
    np.add.at(Avertex[:, 0], f1, Acorner[:, 1])
    np.add.at(Avertex[:, 0], f2, Acorner[:, 2])

    # ----------------------------------------------------------------
    # Initial per-vertex coordinate frame (up, vp)
    # up[v] = last e_norm assigned (last face in face list that owns v)
    # Then orthogonalise against vertex normal and compute vp.
    # ----------------------------------------------------------------
    up = np.zeros((nv, 3))
    up[f0] = e2_norm
    up[f1] = e0_norm
    up[f2] = e1_norm

    # Vectorised orthogonalisation: up = cross(up, Vnorm), then normalise
    up = np.cross(up, VertexNormals)
    up = tut.unitize(up)
    vp = np.cross(VertexNormals, up)

    print("Finished calculating vertex normals")
    return VertexNormals, Avertex, Acorner, up, vp


def principal_curvatures(FV, VertexSFM, up, vp):
    """
    Calculates the principal curvatures and prncipal directions
    :param FV: triangular mesh
    :param VertexSFM: second fundemental matrix for each vertex
    :param up: vertex local coordinate frame
    :param vp: vertex local coordinate frame
    :return:
    PrincipalCurvature : Matrix containing pricipale curvatures
    ( dim = 2 * Number of vertices )
    PrincipalDi1 , PrincipalDi2 : First and second principal directions
    """

    print("Calculating Principal Components ... Please wait")

    "Calculate principal curvatures"
    PrincipalCurvature = np.zeros((2, np.shape(FV.vertices)[0]))
    PrincipalDi1, PrincipalDi2 = [
        np.zeros((np.shape(FV.vertices)[0], 3)),
        np.zeros((np.shape(FV.vertices)[0], 3)),
    ]
    for i in range(np.shape(FV.vertices)[0]):
        npp = np.cross(up[i, :], vp[i, :])
        r_old_u, r_old_v = rotate_coordinate_system(up[i, :], vp[i, :], npp)
        ku = VertexSFM[i][0][0]
        kuv = VertexSFM[i][0][1]
        kv = VertexSFM[i][1][1]
        c, s, tt = 1, 0, 0
        if kuv != 0:
            "Jacobi rotation to diagonalize"
            h = 0.5 * (kv - ku) / kuv
            if h < 0:
                tt = 1 / (h - np.sqrt(1 + h**2))
            else:
                tt = 1 / (h + np.sqrt(1 + h**2))
            c = 1 / np.sqrt(1 + tt**2)
            s = tt * c
        k1 = ku - tt * kuv
        k2 = kv + tt * kuv
        if abs(k1) >= abs(k2):
            PrincipalDi1[i, :] = c * r_old_u - s * r_old_v
        else:
            [k1, k2] = [k2, k1]
            PrincipalDi1[i, :] = s * r_old_u + c * r_old_v
        PrincipalDi2[i, :] = np.cross(npp, PrincipalDi1[i, :])
        PrincipalCurvature[0][i] = k1
        PrincipalCurvature[1][i] = k2

        # Fix 4: replace print("Nan") with warnings.warn so callers can
        # filter or promote the warning, and so the problem is surfaced
        # without breaking downstream code.
        if np.isnan(k1) or np.isnan(k2):
            warnings.warn(
                f"NaN principal curvature at vertex {i}. "
                "Possible cause: degenerate face or zero-area triangle "
                "near this vertex.",
                RuntimeWarning,
                stacklevel=2,
            )

    print("Finished Calculating principal components")
    return PrincipalCurvature, PrincipalDi1, PrincipalDi2


def rotate_coordinate_system(up, vp, nf):
    """
    RotateCoordinateSystem performs the rotation of the vectors up and vp
    to the plane defined by nf as its normal vector
    :param up: vectors to be rotated (vertex coordinate system)
    :param vp: vectors to be rotated (vertex coordinate system)
    :param nf: face normal
    :return:
    r_new_u,r_new_v : new rotated vectors
    """

    r_new_u = up
    r_new_v = vp
    npp = np.cross(up, vp) / np.linalg.norm(np.cross(up, vp))
    ndot = np.dot(nf, np.transpose(npp))
    if ndot <= -1:
        r_new_u = -r_new_u
        r_new_v = -r_new_v
    perp = nf - ndot * npp
    dperp = (npp + nf) / (1 + ndot)
    r_new_u = r_new_u - dperp * np.dot(perp, np.transpose(r_new_u))
    r_new_v = r_new_v - dperp * np.dot(perp, np.transpose(r_new_v))

    return r_new_u, r_new_v


def decompose_curvature(in_curv):
    """
    Decompose the principal curvatures of a mesh in ShapeIndex and curvedness.
    Implementation based on:
    'Surface shape and curvature scales'
    Jan J. Koenderink & Andrea J. van Doorn
    Image and Vision Computing, Volume 10, Issue 8, October 1992, pp. 557-564.

    Fix 3: handle umbilic points (k1 == k2) where the denominator
    (k2 - k1) is zero. The original code produced NaN/inf for the entire
    mesh on a perfect sphere. Shape index is undefined at umbilics; by
    convention we return sign(k1+k2) (i.e. ±1).
    """
    curvatures = np.array(
        (np.maximum(in_curv[0], in_curv[1]),
         np.minimum(in_curv[0], in_curv[1]))
    )
    numer = curvatures[0, :] + curvatures[1, :]
    denom = curvatures[1, :] - curvatures[0, :]
    # At umbilic points denom == 0; shape index is ±1 by convention.
    # np.where evaluates both branches before masking, so we suppress the
    # divide-by-zero warning that would otherwise fire on umbilic vertices.
    with np.errstate(divide='ignore', invalid='ignore'):
        shapeIndex = np.where(
            np.abs(denom) < 1e-12,
            np.sign(numer),
            (2 / np.pi) * np.arctan(numer / denom)
        )
    curvedness = np.sqrt((curvatures[0, :] ** 2 + curvatures[1, :] ** 2) / 2)
    return shapeIndex, curvedness


def curvedness_shapeIndex(mesh):
    curv = curvatures_and_derivatives(mesh)[0]
    return decompose_curvature(curv)
