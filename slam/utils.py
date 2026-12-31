"""
General-purpose geometric and statistical utilities for slam.

Vector geometry
---------------
angle(vec1, vec2)
    Angle between two 3-D vectors (radians).  Optionally returns the acute
    angle.
dotprod(vec1, vec2)
    Normalised dot product (cosine similarity) of two vectors.
get_rotate_matrix(rot_axis, angle)
    3×3 rotation matrix via the Rodrigues formula.
project_vector2tangent_plane(v_n, v_p)
    Project a batch of vectors onto the tangent plane defined by normal v_n.
project_vector2vector(v_n, v_p)
    Project a batch of vectors onto a direction vector v_n.

Direction comparison (for curvature validation)
------------------------------------------------
compare_analytic_estimated_directions(analytic, estimated)
    Per-vertex angular error between two sets of direction vectors.
compare_analytic_estimated_directions_min(analytic, estimated)
    Like above but takes the minimum error over two candidate directions.

Statistical filtering
---------------------
z_score_filtering(darray, z_thresh=3)
    Replace outlier rows (|z| > z_thresh) with the nearest inlier extreme.
"""

import warnings
import numpy as np
from scipy import stats as sps

# Minimum norm below which a vector is considered zero.
_NORM_EPS = 1e-10


def clamp(val, a, b):
    if val < a:
        return a
    if val > b:
        return b
    return val


def angle(vec1, vec2, use_abs=False, **kwargs):
    """
    Return the angle between two vectors.

    :param vec1: array-like, shape (3,)
    :param vec2: array-like, shape (3,)
    :param use_abs: if True, return the acute angle (i.e. take the absolute
        value of the dot product before computing arccos). The old keyword
        ``abs`` is still accepted for backwards compatibility.
    :return: angle in radians
    """
    # Backwards-compatibility shim: accept the old `abs` keyword argument.
    if 'abs' in kwargs:
        use_abs = kwargs.pop('abs')
    dp = dotprod(vec1, vec2)
    if use_abs:
        dp = np.abs(dp)
    return np.arccos(clamp(dp, -1, 1))


def dotprod(vec1, vec2):
    """
    Return the normalised dot product between two vectors (cosine similarity).

    :param vec1: array-like, shape (3,)
    :param vec2: array-like, shape (3,)
    :return: float in [-1, 1], or NaN if either vector has zero norm
        (a RuntimeWarning is emitted in that case)
    """
    denom = np.sqrt(np.dot(vec1, vec1) * np.dot(vec2, vec2))
    if denom < _NORM_EPS:
        warnings.warn(
            "dotprod: one or both input vectors have zero norm; "
            "returning NaN.",
            RuntimeWarning,
            stacklevel=2,
        )
        return np.nan
    return np.dot(vec1, vec2) / denom


def compare_analytic_estimated_directions(
    analytic_directions, estimated_directions, use_abs=False, **kwargs
):
    """
    Compare analytic principal directions with estimated directions.

    Fully vectorised (no Python loop over vertices).

    :param analytic_directions: (n, 3) array
    :param estimated_directions: (n, 3) array
    :param use_abs: if True, use the acute angle (absolute dot product).
        Renamed from `abs` to avoid shadowing the Python built-in.
    :return: (angular_error (n,), dotprods (n,))
    """
    # Backwards-compatibility shim: accept the old `abs` keyword argument.
    if 'abs' in kwargs:
        use_abs = kwargs.pop('abs')
    # Row-wise dot products
    dotprods = np.sum(analytic_directions * estimated_directions, axis=1)
    norms = (np.linalg.norm(analytic_directions, axis=1) *
             np.linalg.norm(estimated_directions, axis=1))
    # Avoid division by zero
    safe = norms > _NORM_EPS
    dotprods_norm = np.where(safe, dotprods / np.where(safe, norms, 1.0),
                             np.nan)
    if use_abs:
        dotprods_norm = np.abs(dotprods_norm)
    angular_error = np.arccos(np.clip(dotprods_norm, -1.0, 1.0))
    return angular_error, dotprods_norm


def compare_analytic_estimated_directions_min(
    analytic_directions, estimated_directions
):
    """
    Compare analytic principal directions with estimated directions,
    taking the minimum angular error over both estimated directions.

    Fully vectorised (no Python loop over vertices).

    :param analytic_directions: (n, 3) array
    :param estimated_directions: (n, 3, 2) array — two candidate directions
    :return: (angular_error (n,), dotprods (n, 2))
    """
    n = analytic_directions.shape[0]
    dotprods = np.zeros((n, 2))
    angular_error = np.zeros(n)

    for k in range(2):
        est = estimated_directions[:, :, k]
        raw = np.sum(analytic_directions * est, axis=1)
        norms = (np.linalg.norm(analytic_directions, axis=1) *
                 np.linalg.norm(est, axis=1))
        safe = norms > _NORM_EPS
        dotprods[:, k] = np.where(safe, raw / np.where(safe, norms, 1.0),
                                  np.nan)

    angle0 = np.arccos(np.clip(dotprods[:, 0], -1.0, 1.0))
    angle1 = np.arccos(np.clip(dotprods[:, 1], -1.0, 1.0))
    angular_error = np.minimum(
        np.mod(angle0, np.pi / 4),
        np.mod(angle1, np.pi / 4),
    )
    return angular_error, dotprods


def get_rotate_matrix(rot_axis, angle):
    """
    For a rotation axis and angle, compute the 3×3 rotation matrix using the
    Rodrigues formula.

    :param rot_axis: array-like, shape (3,) — rotation axis (need not be unit)
    :param angle: float — rotation angle in radians
    :return: (3, 3) float64 rotation matrix
    :raises ValueError: if rot_axis has (near-)zero norm
    """
    rot_axis = np.asarray(rot_axis, dtype=float)
    axis_norm = np.linalg.norm(rot_axis)
    if axis_norm < _NORM_EPS:
        raise ValueError(
            f"The axis of rotation cannot be zero (norm={axis_norm:.2e}).")

    # Normalise the rotation axis
    r_n = rot_axis / axis_norm
    # Use float64 throughout for numerical precision
    rot_matrix = np.zeros((3, 3), dtype=float)

    cos_theta = np.cos(angle)
    sin_theta = np.sin(angle)
    x, y, z = r_n[0], r_n[1], r_n[2]

    rot_matrix[0, 0] = cos_theta + (1 - cos_theta) * x ** 2
    rot_matrix[0, 1] = (1 - cos_theta) * x * y - sin_theta * z
    rot_matrix[0, 2] = (1 - cos_theta) * x * z + sin_theta * y

    rot_matrix[1, 0] = (1 - cos_theta) * y * x + sin_theta * z
    rot_matrix[1, 1] = cos_theta + (1 - cos_theta) * y ** 2
    rot_matrix[1, 2] = (1 - cos_theta) * y * z - sin_theta * x

    rot_matrix[2, 0] = (1 - cos_theta) * z * x - sin_theta * y
    rot_matrix[2, 1] = (1 - cos_theta) * z * y + sin_theta * x
    rot_matrix[2, 2] = cos_theta + (1 - cos_theta) * z ** 2

    return rot_matrix


def project_vector2tangent_plane(v_n, v_p):
    """
    Project vectors v_p onto the tangent plane whose normal is v_n.

    :param v_n: array of (3,) float — normal vector (must be non-zero)
    :param v_p: array of (n, 3) float — vectors to project
    :return: v_t (n, 3) float — projected vectors
    :raises ValueError: if v_n has (near-)zero norm
    """
    n_norm = np.linalg.norm(v_n)
    if n_norm < _NORM_EPS:
        raise ValueError(
            f"v_n must be a non-zero vector (norm={n_norm:.2e}).")
    unitev_n = v_n / n_norm

    coeff_v_pn = np.dot(v_p, unitev_n)
    coeff = coeff_v_pn.reshape([coeff_v_pn.size, 1])
    v_pn = coeff * unitev_n
    v_t = v_p - np.array(v_pn)
    return v_t


def project_vector2vector(v_n, v_p):
    """
    Project vectors v_p onto the direction v_n.

    v_pn = (v_p · v_n / |v_n|) * unit(v_n)

    :param v_n: array of (3,) float — direction vector (must be non-zero)
    :param v_p: array of (n, 3) float — vectors to project
    :return: (n, 3) float — projection results
    :raises ValueError: if v_n has (near-)zero norm
    """
    n_norm = np.linalg.norm(v_n)
    if n_norm < _NORM_EPS:
        raise ValueError(
            f"v_n must be a non-zero vector (norm={n_norm:.2e}).")
    unitev_n = v_n / n_norm

    coeff_v_pn = np.dot(v_p, unitev_n)
    coeff = coeff_v_pn.reshape([coeff_v_pn.size, 1])
    v_pn = coeff * unitev_n
    return v_pn


def z_score_filtering(darray, z_thresh=3):
    """
    Replace outlier values in darray with the nearest non-outlier extreme.

    For each row, values with |z-score| > z_thresh are replaced:
    - positive outliers → max of non-outlier values
    - negative outliers → min of non-outlier values

    Rows with fewer than 2 elements are left unchanged (z-score undefined).
    Rows where all values are identical produce no outliers (z-score = 0).

    :param darray: numpy array, shape (n_rows, n_cols)
    :param z_thresh: z-score threshold (default 3)
    :return: filtered array of same shape
    """
    filtered_darray = darray.copy()
    for ind, d in enumerate(darray):
        if len(d) < 2:
            # z-score requires at least 2 elements; skip this row
            continue
        z = sps.zscore(d)
        # zscore may return NaN on constant rows (catastrophic cancellation);
        # treat NaN z-scores as non-outliers.
        z = np.where(np.isnan(z), 0.0, z)
        outliers_pos = z > z_thresh
        outliers_neg = z < -z_thresh
        outliers = outliers_pos | outliers_neg
        if not np.any(outliers):
            continue
        replace_value_pos = np.max(d[~outliers])
        replace_value_neg = np.min(d[~outliers])
        filtered_darray[ind, outliers_pos] = replace_value_pos
        filtered_darray[ind, outliers_neg] = replace_value_neg
    return filtered_darray
