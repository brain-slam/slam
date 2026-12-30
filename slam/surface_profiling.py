"""
Surface profiling for cortical mesh analysis.

Surface profiling computes, for each vertex of a cortical mesh, a set of
*profiles* — ordered samples taken along geodesic rays that emanate from the
vertex in multiple directions.  The sampling is done by intersecting a family
of planes (rotated by *rot_angle* around the vertex normal) with the local
mesh patch and walking along the resulting lines.

References:
    Tianqi Song et al., “Ensemble Learning for the Detection of
    Pli-de-Passages in the Superior Temporal Sulcus,”
    NeuroImage 265 (January 2023): 119776,
    https://doi.org/10.1016/j.neuroimage.2022.119776.

    Kaiming Li et al., “Gyral Folding Pattern Analysis via Surface Profiling,”
    NeuroImage 52, no. 4 (2010): 1202–14,
    https://doi.org/10.1016/j.neuroimage.2010.04.263.

Main entry points
-----------------
cortical_surface_profiling
    Compute 2-D profile coordinates for every vertex of a mesh.
surface_profiling_vert
    Compute 3-D profile points for a single vertex (first round).
second_round_profiling_vert
    Like surface_profiling_vert but also returns face indices for barycentric
    texture interpolation.
get_texture_value_on_profile
    Interpolate a texture at all profile sampling points.
"""

import numpy as np
from scipy.spatial.distance import cdist
import trimesh
import trimesh.intersections
import trimesh.triangles

import slam.geodesics
import slam.utils as utils

#: Epsilon for near-zero segment-length checks.
_EPS = np.finfo(float).eps * 100


def cortical_surface_profiling(mesh, rot_angle, r_step, max_samples):
    """Compute 2-D profile coordinates for every vertex of a cortical mesh.

    For each vertex, a local geodesic neighbourhood is extracted and
    ``int(360 / rot_angle)`` profiles are sampled by rotating a cutting plane
    around the vertex normal.  The resulting 3-D points are projected onto a
    local 2-D coordinate system aligned with the tangent plane.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        The cortical surface mesh.
    rot_angle : float
        Angular step between consecutive profiles (degrees).
    r_step : float
        Length of each sampling step along a profile.
    max_samples : int
        Maximum number of sampling points per profile.

    Returns
    -------
    profile_samples_x : ndarray, shape (N_vertices, N_profiles, N_samples)
        x-coordinates (tangential) of profile points.
    profile_samples_y : ndarray, shape (N_vertices, N_profiles, N_samples)
        y-coordinates (normal) of profile points.
    """
    vert = mesh.vertices
    poly = mesh.faces.astype(np.int32)
    norm = mesh.vertex_normals

    area_radius = r_step * max_samples * 2
    area_geodist = slam.geodesics.local_gdist_matrix(mesh, area_radius)

    profile_samples_x = []
    profile_samples_y = []

    for i in range(len(vert)):
        vert_i = vert[i]
        vert_norm_i = norm[i]

        vert_distmap = area_geodist[i].toarray()[0]
        area_geodist_v = np.where(vert_distmap > 0)[0]
        area_geodist_faces = vert2poly_indices(area_geodist_v, poly)
        intersect_mesh = mesh.submesh(np.array([area_geodist_faces]))[0]

        init_rot_dir = np.array([1, 1, 1]) - vert_i

        sam_prof = surface_profiling_vert(
            vert_i, vert_norm_i, init_rot_dir,
            rot_angle, r_step, max_samples, intersect_mesh,
        )

        sample_x, sample_y = compute_profile_coord_x_y(
            sam_prof, vert[i], norm[i])

        profile_samples_x.append(sample_x)
        profile_samples_y.append(sample_y)

    return np.array(profile_samples_x), np.array(profile_samples_y)


def surface_profiling_vert(
    vertex, vert_norm, init_rot_dir, rot_angle, r_step, max_samples, mesh
):
    """Compute 3-D profile sampling points for a single vertex.

    Parameters
    ----------
    vertex : ndarray, shape (3,)
        Centre vertex.
    vert_norm : ndarray, shape (3,)
        Vertex normal.
    init_rot_dir : ndarray, shape (3,)
        Initial rotation direction R0 (projected onto the tangent plane).
    rot_angle : float
        Angular step between profiles (degrees).
    r_step : float
        Sampling step length.
    max_samples : int
        Number of sampling points per profile.
    mesh : trimesh.Trimesh
        Local mesh patch used for plane–mesh intersections.

    Returns
    -------
    ndarray, shape (N_profiles, N_samples, 3)
        Profile points in 3-D.
    """
    profile_list = []
    vertex = np.array(vertex)

    rot_vec0 = utils.project_vector2tangent_plane(vert_norm, init_rot_dir)[0]
    round_angle = 360

    for i in range(int(round_angle / rot_angle)):
        rot_angle_alpha = (i * rot_angle) / 360.0 * 2 * np.pi
        rot_mat_alpha = utils.get_rotate_matrix(vert_norm, rot_angle_alpha)
        rot_vec_alpha = np.dot(rot_vec0, rot_mat_alpha)
        p_norm = np.cross(vert_norm, rot_vec_alpha)

        intersect_lines = trimesh.intersections.mesh_plane(
            mesh, p_norm, vertex)

        points_i, _, _ = select_points_orientation(
            intersect_lines, rot_vec_alpha, vertex, vert_norm)

        points_profile = compute_profiles_sampling_points(
            points_i, vertex, max_samples, r_step)

        profile_list.append(points_profile)

    return np.array(profile_list)


def second_round_profiling_vert(
    vertex, vert_norm, init_rot_dir, rot_angle, r_step, max_samples,
    mesh, mesh_face_index,
):
    """Profile sampling with face-index tracking for texture interpolation.

    Like :func:`surface_profiling_vert` but also returns, for each sampling
    point, the index of the face it belongs to (in the global mesh).

    Parameters
    ----------
    vertex : ndarray, shape (3,)
    vert_norm : ndarray, shape (3,)
    init_rot_dir : ndarray, shape (3,)
    rot_angle : float
    r_step : float
    max_samples : int
    mesh : trimesh.Trimesh
        Local mesh patch.
    mesh_face_index : ndarray of int
        Global face indices corresponding to *mesh*'s faces.

    Returns
    -------
    profile_points : ndarray, shape (N_profiles, N_samples, 3, 3)
        For each sample: ``[p1, p2, sample_point]``.
    profile_intersect_faces : ndarray of int, shape (N_profiles, N_samples)
        Global face index for each sample point.
    """
    profile_points = []
    profile_intersect_faces = []
    vertex = np.array(vertex)

    rot_vec0 = utils.project_vector2tangent_plane(vert_norm, init_rot_dir)[0]
    round_angle = 360

    for i in range(int(round_angle / rot_angle)):
        rot_angle_alpha = (i * rot_angle) / 360.0 * 2 * np.pi
        rot_mat_alpha = utils.get_rotate_matrix(vert_norm, rot_angle_alpha)
        rot_vec_alpha = np.dot(rot_vec0, rot_mat_alpha)
        p_norm = np.cross(vert_norm, rot_vec_alpha)

        intersect_lines, faces = trimesh.intersections.mesh_plane(
            mesh, p_norm, vertex, return_faces=True)

        intersect_fm_index = mesh_face_index[faces]

        orient_points_i, orient_p_id, ori_lines_id = select_points_orientation(
            intersect_lines, rot_vec_alpha, vertex, vert_norm)

        orient_face_id = intersect_fm_index[ori_lines_id]

        points_interp_profile, cor_faces_index = (
            compute_profiles_sampling_points(
                orient_points_i,
                vertex,
                max_samples,
                r_step, orient_face_id))

        profile_points.append(points_interp_profile)
        profile_intersect_faces.append(cor_faces_index)

    return np.array(profile_points), np.array(profile_intersect_faces)


def compute_profiles_sampling_points(
    points_intersect, origin, max_samples, r_step, face_id=None
):
    """Calculate sampling points along a single profile.

    Parameters
    ----------
    points_intersect : ndarray, shape (n, 3)
        Ordered intersection points along the profile ray (from origin).
    origin : ndarray, shape (3,)
        Centre vertex.
    max_samples : int
        Number of sampling points to generate.
    r_step : float
        Spacing between consecutive samples.
    face_id : ndarray of int or None
        Global face indices for each intersection point.  When provided,
        the function also returns the face index for each sample.

    Returns
    -------
    When *face_id* is None:
        profile_points : list of ndarray, shape (max_samples, 3)
    When *face_id* is given:
        points_interpolate_profile : list of [p1, p2, sample_point]
        cor_faces_index : list of int
    """
    if len(points_intersect) == 0:
        profile_points = list(np.zeros([max_samples, 3]))
        return profile_points

    cumulative_length = np.linalg.norm(points_intersect[0] - origin)
    subtracted_length = 0.0
    count_i = 0
    exceed_index = 0
    exceed_bool = True
    count_max = len(points_intersect)

    profile_points = []
    points_interpolate_profile = []
    cor_faces_index = []

    for j in range(max_samples):
        sample_dist = (j + 1) * r_step
        if sample_dist <= cumulative_length and count_i == 0:
            point0 = origin
            point1 = points_intersect[0]
        elif sample_dist <= cumulative_length and count_i != 0:
            point0 = points_intersect[count_i - 1]
            point1 = points_intersect[count_i]
        else:
            subtracted_length = cumulative_length
            count_i += 1
            if count_i == count_max:
                if exceed_bool:
                    exceed_index = j
                    exceed_bool = False
                count_i -= 1
                sample_dist = (exceed_index + 1) * r_step
                point0 = points_intersect[count_i - 1]
                point1 = points_intersect[count_i]
            else:
                point0 = points_intersect[count_i - 1]
                point1 = points_intersect[count_i]
                cumulative_length += np.linalg.norm(point1 - point0)

        seg_len = np.linalg.norm(point1 - point0)
        if seg_len < _EPS:
            alpha = 0.0
        else:
            alpha = (sample_dist - subtracted_length) / seg_len

        sample_point = (1.0 - alpha) * point0 + alpha * point1

        profile_points.append(sample_point)
        points_interpolate_profile.append([point0, point1, sample_point])
        if face_id is not None:
            cor_faces_index.append(face_id[count_i])

    if face_id is None:
        return profile_points

    return points_interpolate_profile, cor_faces_index


def vert2poly_indices(vertex_array, poly_array):
    """Return the unique face indices that contain
    any vertex in *vertex_array*.

    Uses vectorised NumPy operations (``np.isin``) rather than a Python loop,
    giving O(V + F) complexity instead of O(V · F).

    Parameters
    ----------
    vertex_array : array-like of int
        Vertex indices to look up.
    poly_array : ndarray, shape (n_faces, 3)
        Face-vertex connectivity matrix.

    Returns
    -------
    ndarray of int
        Sorted unique face indices.
    """
    mask = np.isin(poly_array, vertex_array)
    face_indices = np.where(mask.any(axis=1))[0]
    return face_indices


def select_points_orientation(intersect_points, r_alpha, origin, norm):
    """Select and order intersection points in a given orientation.

    Parameters
    ----------
    intersect_points : ndarray, shape (n, 2, 3)
        Line segments from the mesh–plane intersection.
    r_alpha : ndarray, shape (3,)
        Orientation vector (direction of the current profile).
    origin : ndarray, shape (3,)
        Centre vertex.
    norm : ndarray, shape (3,)
        Normal at the centre vertex.

    Returns
    -------
    orient_points : ndarray, shape (k, 3)
        Points in the requested orientation, ordered by distance from origin.
    orient_p_indices : ndarray of int, shape (k,)
        Point indices into the flattened intersection array.
    ori_lines_indices : ndarray of int, shape (k,)
        Line indices (``orient_p_indices // 2``).
    """
    points_i = intersect_points.reshape(intersect_points.size // 3, 3)

    p_idx, count_coord = np.unique(
        np.where(points_i == origin)[0], return_counts=True)
    origin_index = p_idx[np.where(count_coord == 3)[0]]

    if len(origin_index) == 0:
        return [], [], []

    ordered_points, ordered_p_indices = radial_sort(points_i, origin, norm)

    orientation_vec = np.dot(ordered_points - origin, r_alpha)
    orient_point_idx = np.where(orientation_vec > 0)[0][::2]
    orient_points = ordered_points[orient_point_idx]
    orient_p_indices = ordered_p_indices[orient_point_idx]

    p2o_len = cdist(orient_points, np.array([origin]),
                    metric="euclidean").ravel()
    ordered_p2o = np.argsort(p2o_len)
    orient_points = orient_points[ordered_p2o]
    orient_p_indices = orient_p_indices[ordered_p2o]
    ori_lines_indices = orient_p_indices // 2

    return orient_points, orient_p_indices, ori_lines_indices


def radial_sort(points, origin, normal):
    """Sort points radially (by angle) around an axis.

    Derived from ``trimesh.points.radial_sort`` but also returns the original
    indices so that downstream code can track which point went where.

    Parameters
    ----------
    points : ndarray, shape (n, 3)
    origin : ndarray, shape (3,)
    normal : ndarray, shape (3,)

    Returns
    -------
    ordered_points : ndarray, shape (n, 3)
    sorted_indices : ndarray of int, shape (n,)
    """
    axis0 = np.array([normal[0], normal[2], -normal[1]])
    axis1 = np.cross(normal, axis0)
    pt_vec = points - origin
    pr0 = np.dot(pt_vec, axis0)
    pr1 = np.dot(pt_vec, axis1)
    angles = np.arctan2(pr0, pr1)
    order = np.argsort(angles)
    return points[order], order


def compute_profile_coord_x_y(profile, origin, normal):
    """Project 3-D profile points into a local 2-D coordinate system.

    Parameters
    ----------
    profile : ndarray, shape (N_profiles, N_samples, 3)
        3-D profile sampling points.
    origin : ndarray, shape (3,)
        Centre vertex.
    normal : ndarray, shape (3,)
        Vertex normal (defines the y-axis).

    Returns
    -------
    x : ndarray, shape (N_profiles, N_samples)
        Tangential distance from the centre vertex.
    y : ndarray, shape (N_profiles, N_samples)
        Normal (depth) signed displacement from the tangent plane.
    """
    num_prof = len(profile)
    num_sample = len(profile[0])
    profile_samples = profile.reshape([num_prof * num_sample, 3])

    pro_sam_vec = profile_samples - origin
    vec_x = utils.project_vector2tangent_plane(normal, pro_sam_vec)
    vec_y = utils.project_vector2vector(normal, pro_sam_vec)

    length_x = np.linalg.norm(vec_x, axis=1)
    x = length_x.reshape([num_prof, num_sample])

    sign_y = np.sign((profile_samples - origin).dot(normal))
    length_y = np.linalg.norm(vec_y, axis=1) * sign_y
    y = length_y.reshape([num_prof, num_sample])

    return x, y


def get_texture_value_on_profile(
    texture, mesh, profiling_samples, profiling_samples_fid
):
    """Interpolate texture values at all profile sampling points.

    Parameters
    ----------
    texture : slam.texture.TextureND
        Texture defined on *mesh*.
    mesh : trimesh.Trimesh
    profiling_samples : ndarray, shape (N, N_p, N_s, 3, 3)
        Output of :func:`second_round_profiling_vert` for N centre vertices.
    profiling_samples_fid : ndarray of int, shape (N, N_p, N_s)
        Face indices corresponding to each sample point.

    Returns
    -------
    texture_profile : ndarray, shape (N, N_p, N_s)
        Interpolated texture values.
    """
    barycentric_coord = compute_profile_barycentric_para(
        profiling_samples, mesh, profiling_samples_fid)
    tex_arr = texture.darray[0]
    return compute_profile_texture_barycentric(
        tex_arr, mesh, profiling_samples_fid, barycentric_coord)


def compute_profile_barycentric_para(profile_sample_points, mesh, triangle_id):
    """Compute barycentric coordinates of profile sampling points.

    Parameters
    ----------
    profile_sample_points : ndarray, shape (N, N_p, N_s, 3, 3)
        ``[:, :, :, 2]`` contains the actual 3-D sample points.
    mesh : trimesh.Trimesh
    triangle_id : ndarray of int, shape (N, N_p, N_s)

    Returns
    -------
    barycentric : ndarray, shape (N, N_p, N_s, 3)

    Raises
    ------
    ValueError
        If *profile_sample_points* does not have 5 dimensions.
    """
    if profile_sample_points.ndim != 5:
        raise ValueError(
            f"profile_sample_points must have shape (N, N_p, N_s, 3, 3), "
            f"got shape {profile_sample_points.shape}."
        )

    vert = mesh.vertices
    poly = mesh.faces

    sample_points_profile = profile_sample_points[:, :, :, 2]
    sample_points = sample_points_profile.reshape(
        sample_points_profile.size // 3, 3)

    triangle_id_flat = triangle_id.reshape(triangle_id.size)
    triangles_v = vert[poly[triangle_id_flat]]

    barycentric = trimesh.triangles.points_to_barycentric(
        triangles_v, sample_points)
    return barycentric.reshape(
        len(sample_points_profile),
        len(sample_points_profile[0]),
        len(sample_points_profile[0][0]),
        3,
    )


def compute_profile_texture_barycentric(
        texture, mesh, triangle_id, barycentric_coord):
    """Interpolate texture values at profile points
    using barycentric coordinates.

    Parameters
    ----------
    texture : ndarray, shape (n_vertices,)
    mesh : trimesh.Trimesh
    triangle_id : ndarray of int, shape (N, N_p, N_s)
    barycentric_coord : ndarray, shape (N, N_p, N_s, 3)

    Returns
    -------
    ndarray, shape (N, N_p, N_s)
    """
    num_profiles = len(barycentric_coord)
    num_areas = len(barycentric_coord[0])
    num_sides = len(barycentric_coord[0][0])
    poly = mesh.faces

    triangle_id_flat = triangle_id.reshape(triangle_id.size)
    barycentric = barycentric_coord.reshape(barycentric_coord.size // 3, 3)

    feature_tri_points = texture[poly[triangle_id_flat]]
    texture_profile = np.dot(feature_tri_points * barycentric, [1, 1, 1])
    return texture_profile.reshape(num_profiles, num_areas, num_sides)
