"""
Generate parametric surface meshes for testing and benchmarking.

Available surfaces
------------------
* Quadric     ``Z = K1 X² + K2 Y²`` → :func:`generate_quadric`
* Paraboloid  ``Z = A Y²``          → :func:`generate_paraboloid_regular`
* Hinge                             → :func:`generate_hinge`
* Ellipsoid           → :func:`generate_ellipsoid` / :func:`generate_ellipsiod`
* Sphere (icosphere)                → :func:`generate_sphere_icosahedron`
* Sphere (random)                   → :func:`generate_sphere_random_sampling`

Analytic curvature helpers (for quadric surfaces)
-------------------------------------------------
* :func:`quadric`
* :func:`quadric_curv_gauss`
* :func:`quadric_curv_mean`
* :func:`compute_weingarten_map`
* :func:`compute_principal_directions`
* :func:`compute_all_principal_directions`
* :func:`compute_all_principal_directions_3D`
"""

import numpy as np
from scipy.spatial import Delaunay
from scipy.optimize import newton
import trimesh
from trimesh import creation as tcr
import slam.topology as stop


# ---------------------------------------------------------------------------
# Surface generators
# ---------------------------------------------------------------------------

def generate_hinge(
    n_hinge=3, n_step=50,
    min_coord=-1 / 5, max_coord=1 / 5, regularity="regular"
):
    """Generate a hinge-shaped surface.

    Parameters
    ----------
    n_hinge : int
        Number of hinges.
    n_step : int
        Number of sampling steps along each axis.
    min_coord, max_coord : float
        Domain bounds in both x and y directions.
    regularity : str
        ``'regular'`` or ``'irregular'`` — controls exponent range and
        amplitude.

    Returns
    -------
    trimesh.Trimesh
    """
    xmin, xmax = min_coord, max_coord
    ymin, ymax = min_coord, max_coord

    x = np.linspace(xmin, xmax, n_step)
    y = np.linspace(ymin, ymax, n_step)
    X, Y = np.meshgrid(x, y)
    X = X.flatten()
    Y = Y.flatten()

    faces_tri = Delaunay(np.vstack((X, Y)).T, qhull_options="QJ Qt Qbb")

    R = np.sqrt(X ** 2 + Y ** 2)
    Phi = np.arctan2(Y, X)

    if regularity == "regular":
        alpha_min, alpha_max, amplitude = 2, 4, 3
    else:
        alpha_min, alpha_max, amplitude = 0.5, 2, 0.5

    exponent = (alpha_max - alpha_min) / 2 * np.cos(n_hinge * Phi) + (
        alpha_min + alpha_max
    ) / 2
    Z = -amplitude * R ** exponent
    coords = np.stack([X, Y, Z])
    return trimesh.Trimesh(
        faces=faces_tri.simplices, vertices=coords.T, process=False)


# ---------------------------------------------------------------------------
# Quadric helpers
# ---------------------------------------------------------------------------

def quadric(K1, K2):
    """Return the quadric function ``f(x, y) = K1 x² + K2 y²``.

    Parameters
    ----------
    K1, K2 : float

    Returns
    -------
    callable(x, y) → float
    """
    def fonction(x, y):
        return K1 * x ** 2 + K2 * y ** 2
    return fonction


def quadric_curv_gauss(K):
    """Return a function that evaluates the analytic Gaussian curvature of
    the quadric ``z = K[0] x² + K[1] y²`` at given (x, y) coordinates.

    Parameters
    ----------
    K : array-like, shape (2,)
        ``[K1, K2]`` principal curvature coefficients.

    Returns
    -------
    callable(x, y) → float
    """
    K1 = K[0]
    K2 = K[1]

    def curv_gauss(x, y):
        num = 4 * K1 * K2
        denom = (1 + 4 * K1 ** 2 * x ** 2 + 4 * K2 ** 2 * y ** 2) ** 2
        return num / denom

    return curv_gauss


def quadric_curv_mean(K):
    """Return a function that evaluates the analytic mean curvature of
    the quadric ``z = K[0] x² + K[1] y²`` at given (x, y) coordinates.

    Parameters
    ----------
    K : array-like, shape (2,)
        ``[K1, K2]`` principal curvature coefficients.

    Returns
    -------
    callable(x, y) → float
    """
    K1 = K[0]
    K2 = K[1]

    def curv_mean(x, y):
        num = -(
            2 * K2 * (1 + 4 * K1 ** 2 * x ** 2)
            + 2 * K1 * (1 + 4 * K2 ** 2 * y ** 2)
        )
        denom = 2 * (1 + 4 * K1 ** 2 * x ** 2
                     + 4 * K2 ** 2 * y ** 2) ** (3 / 2)
        return num / denom

    return curv_mean


# ---------------------------------------------------------------------------

def adaptive_sampling(ymax, K, step):
    """Sample ``[-ymax, ymax]`` such that ``f(y) = K y²`` is uniformly sampled
    in arc-length.

    Uses the curvilinear abscissa
    ``s(x) = [2Kx√((2Kx)²+1) + arcsinh(2Kx)] / (4K)``
    sampled uniformly, then inverted via Newton's method.

    Parameters
    ----------
    ymax : float
    K : float
        Amplitude of the paraboloid.
    step : float
        Desired sampling step when K = 0.

    Returns
    -------
    y_pos : ndarray
        Sampled y coordinates.
    curve_samples : ndarray
        Corresponding arc-length abscissa values.
    """
    def f(x):
        return (
            2 * K * x * np.sqrt((2 * K * x) ** 2 + 1)
            + np.arcsinh(2 * K * x)
        ) / (4 * K)

    curve_length = f(ymax)
    curve_step = np.sqrt(3) / 2 * step
    Npoints = int(np.floor(curve_length / curve_step))
    curve_samples = np.arange(0, curve_length, curve_step)

    y_pos = np.zeros((Npoints + 1,))
    for i in range(Npoints + 1):
        y_pos[i] = newton(lambda x: f(x) - curve_samples[i], curve_samples[i])
    y_pos = np.concatenate([-y_pos[::-1], y_pos[1:]])
    curve_samples = np.concatenate([-curve_samples[::-1], curve_samples[1:]])
    return y_pos, curve_samples


def generate_paraboloid_regular(
    A,
    nstep=50,
    ax=1,
    ay=1,
    random_sampling=False,
    random_distribution_type="gaussian",
    ratio=0.1,
):
    """Generate a regular paraboloid mesh ``Z = A Y²``.

    Parameters
    ----------
    A : float
        Amplitude of the paraboloid.
    nstep : int or float
        Number of steps (int) or step size (float) in x.
    ax : float
        Half-length of the domain in x.
    ay : float
        Half-width of the domain in y.
    random_sampling : bool
    random_distribution_type : str
        ``'gaussian'``, ``'gamma'``, or ``'uniform'``.
    ratio : float
        Noise level relative to step size (used when
         *random_sampling* is True).

    Returns
    -------
    trimesh.Trimesh
    """
    xmin, xmax = -ax, ax
    ymax = ay

    if isinstance(nstep, int):
        stepx = (xmax - xmin) / nstep
    else:
        stepx = nstep

    x = np.arange(xmin, xmax, stepx)
    y, curve_samples = adaptive_sampling(ymax, A, stepx)

    X, Y = np.meshgrid(x, y)
    X[::2] += stepx / 2
    X = X.flatten()
    Y = Y.flatten()
    nb_vert = X.shape[0]

    if random_sampling:
        sigma = stepx * ratio
        rng = np.random.default_rng()
        if random_distribution_type == "gamma":
            theta = rng.uniform(0, 2 * np.pi, nb_vert)
            mean = sigma
            variance = sigma ** 2
            radius = rng.gamma(mean ** 2 / variance, variance / mean, nb_vert)
            X = X + radius * np.cos(theta)
            Y = Y + radius * np.sin(theta)
        elif random_distribution_type == "uniform":
            X = X + rng.uniform(-sigma, sigma, nb_vert)
            Y = Y + rng.uniform(-sigma, sigma, nb_vert)
        else:
            X = X + rng.standard_normal(nb_vert) * sigma
            Y = Y + rng.standard_normal(nb_vert) * sigma

    Xtmp, S = np.meshgrid(x, curve_samples)
    S = S.flatten()
    faces_tri = Delaunay(np.vstack((X, S)).T, qhull_options="QJ Qt Qbb")

    Z = quadric(0, A)(X, Y)
    coords = np.array([X, Y, Z]).T

    paraboloid_mesh = trimesh.Trimesh(
        faces=faces_tri.simplices, vertices=coords, process=False
    )
    return stop.remove_mesh_boundary_faces(
        paraboloid_mesh, face_vertex_number=1)


def generate_quadric(
    K,
    nstep=None,
    equilateral=False,
    ax=1,
    ay=1,
    random_sampling=True,
    ratio=0.2,
    random_distribution_type="gaussian",
):
    """Generate a quadric mesh ``Z = K[0] X² + K[1] Y²``.

    Parameters
    ----------
    K : array-like, shape (2,)
        ``[K1, K2]`` principal curvature coefficients.
    nstep : list of two int or float, optional
        ``[nstepx, nstepy]`` (int) or ``[stepx, stepy]`` (float).
        Default is ``[50, 50]``.
    equilateral : bool
        If True, use an equilateral grid (stepy = stepx * √3/2).
    ax : float
        Half-length of the domain in x.
    ay : float
        Half-width of the domain in y.
    random_sampling : bool
    ratio : float
        Noise level relative to step size.
    random_distribution_type : str
        ``'gaussian'``, ``'gamma'``, or ``'uniform'``.

    Returns
    -------
    trimesh.Trimesh
    """
    if nstep is None:
        nstep = [50, 50]

    xmin, xmax = -ax, ax
    ymin, ymax = -ay, ay

    if equilateral:
        stepx = (xmax - xmin) / nstep[0] if isinstance(
            nstep[0], int) else nstep[0]
        stepy = stepx * np.sqrt(3) / 2
    else:
        stepx = (xmax - xmin) / nstep[0] if isinstance(
            nstep[0], int) else nstep[0]
        stepy = (ymax - ymin) / nstep[1] if isinstance(
            nstep[1], int) else nstep[1]

    x = np.arange(xmin, xmax, stepx)
    y = np.arange(ymin, ymax, stepy)
    X, Y = np.meshgrid(x, y)

    boundary_x = np.logical_or(X.flatten() == xmin, X.flatten() == X.max())
    boundary_y = np.logical_or(Y.flatten() == ymin, Y.flatten() == Y.max())
    boundary = np.where(np.logical_or(boundary_x, boundary_y))[0]

    if equilateral:
        X[::2] += stepx / 2
    X = X.flatten()
    Y = Y.flatten()
    nb_vert = X.shape[0]

    if random_sampling:
        sigma = stepx * ratio
        rng = np.random.default_rng()
        if random_distribution_type == "gamma":
            theta = rng.uniform(0, 2 * np.pi, nb_vert)
            mean = sigma
            variance = sigma ** 2
            radius = rng.gamma(mean ** 2 / variance, variance / mean, nb_vert)
            X = X + radius * np.cos(theta)
            Y = Y + radius * np.sin(theta)
        elif random_distribution_type == "uniform":
            X = X + rng.uniform(-sigma, sigma, nb_vert)
            Y = Y + rng.uniform(-sigma, sigma, nb_vert)
        else:
            X = X + rng.standard_normal(nb_vert) * sigma
            Y = Y + rng.standard_normal(nb_vert) * sigma

    faces_tri = Delaunay(np.vstack((X, Y)).T, qhull_options="QJ Qt Qbb")

    Z = quadric(K[0], K[1])(X, Y)
    coords = np.array([X, Y, Z]).T

    quadric_mesh = trimesh.Trimesh(
        faces=faces_tri.simplices, vertices=coords, process=False
    )

    boundary_faces = stop.ismember(quadric_mesh.faces, boundary)
    face_mask = np.logical_not(np.sum(boundary_faces, 1) >= 3)
    quadric_mesh.update_faces(face_mask)
    quadric_mesh.remove_unreferenced_vertices()

    return quadric_mesh


def generate_ellipsoid(a, b, nstep, random_sampling=False):
    """Generate an ellipsoid mesh.

    Parameters
    ----------
    a : float
        Semi-axis length along x and y.
    b : float
        Semi-axis length along z (via ``sin(θ)``).
    nstep : int
        Number of steps in both θ and φ.
    random_sampling : bool
        If True, use random rather than regular angular sampling.

    Returns
    -------
    trimesh.Trimesh  (convex hull of sampled points)
    """
    if random_sampling:
        THETA = (np.random.rand(nstep * nstep, 1) - 0.5) * np.pi
        PHI = 2 * np.pi * np.random.rand(nstep * nstep, 1)
    else:
        theta = np.linspace(-np.pi / 2, np.pi / 2, nstep)
        phi = np.linspace(0, 2 * np.pi, nstep)
        THETA, PHI = np.meshgrid(theta, phi)

    X = a * np.cos(THETA) * np.cos(PHI)
    Y = b * np.cos(THETA) * np.sin(PHI)
    Z = np.sin(THETA)

    coords = np.array([X, Y, Z]).squeeze().T
    return tri_from_hull(coords)


# Backward-compatible alias (original had a typo)
generate_ellipsiod = generate_ellipsoid


def tri_from_hull(vertices):
    """Return the convex hull of *vertices* as a :class:`trimesh.Trimesh`.

    Parameters
    ----------
    vertices : ndarray, shape (n, 3)

    Returns
    -------
    trimesh.Trimesh
    """
    mesh = trimesh.Trimesh(vertices=vertices, process=False)
    return mesh.convex_hull


def generate_sphere_random_sampling(vertex_number=100, radius=1.0):
    """Generate a sphere mesh by random uniform sampling of the surface.

    Points are drawn from the uniform distribution on the unit sphere using
    the fact that normalised Gaussian 3-vectors are uniformly distributed on
    *S²* (Marsaglia 1972).  A convex hull triangulation is then computed.

    Parameters
    ----------
    vertex_number : int
        Number of vertices in the output mesh.
    radius : float
        Radius of the sphere.

    Returns
    -------
    trimesh.Trimesh
    """
    rng = np.random.default_rng()
    pts = rng.standard_normal((vertex_number, 3))
    norms = np.linalg.norm(pts, axis=1, keepdims=True)
    coords = pts / norms
    if radius != 1.0:
        coords = radius * coords
    return tri_from_hull(coords)


def generate_sphere_icosahedron(subdivisions=3, radius=1.0):
    """Generate a sphere by subdividing an icosahedron.

    Parameters
    ----------
    subdivisions : int
        Number of icosphere subdivisions.  Number of faces grows as
        ``20 * 4 ** subdivisions``.  Keep this ≤ 5 for reasonable mesh sizes.
    radius : float

    Returns
    -------
    trimesh.Trimesh
    """
    return tcr.icosphere(subdivisions=subdivisions, radius=radius)


# ---------------------------------------------------------------------------
# Analytic curvature of quadric
# ---------------------------------------------------------------------------

def compute_weingarten_map(K, x, y):
    """Compute the Weingarten endomorphism of ``z = K[0] x² + K[1] y²``.

    Parameters
    ----------
    K : array-like, shape (2,)
    x, y : float
        Coordinates at which to evaluate the map.

    Returns
    -------
    M : ndarray, shape (2, 2)
        Symmetric Weingarten matrix.
    """
    K1, K2 = K[0], K[1]
    M = np.zeros((2, 2), dtype=float)
    coeff = 4 * K1 * K2 * x * y
    M[0, 0] = K1 * (1 + 4 * K2 ** 2 * y ** 2)
    M[0, 1] = -coeff * K2
    M[1, 0] = -coeff * K1
    M[1, 1] = K2 * (1 + 4 * K1 ** 2 * x ** 2)
    return M


def compute_principal_directions(K, x, y):
    """Compute principal directions of a quadric as eigenvectors of its
    Weingarten matrix.

    Uses :func:`numpy.linalg.eigh` (symmetric eigensolver) which guarantees
    real, sorted eigenvalues.

    Parameters
    ----------
    K : array-like, shape (2,)
    x, y : float

    Returns
    -------
    u_min, u_max : ndarray, shape (2,)
        Principal directions corresponding to κ_min and κ_max respectively.
    """
    M = compute_weingarten_map(K, x, y)
    w, v = np.linalg.eigh(M)   # eigenvalues in ascending order → w[0] ≤ w[1]
    return v[:, 0], v[:, 1]


def compute_local_basis(K, x, y):
    """Compute the local tangent-plane basis of ``z = K[0] x² + K[1] y²``.

    Returns the two tangent vectors
    ``∂/∂x (x, y, z) = (1, 0, 2 K[0] x)`` and
    ``∂/∂y (x, y, z) = (0, 1, 2 K[1] y)``.

    Parameters
    ----------
    K : array-like, shape (2,)
    x, y : float

    Returns
    -------
    e1, e2 : ndarray, shape (1, 3)
    """
    e1 = np.array([[1, 0, 2 * K[0] * x]])
    e2 = np.array([[0, 1, 2 * K[1] * y]])
    return e1, e2


def compute_all_principal_directions(K, vertices):
    """Compute principal directions for all vertices of a quadric, in the
    local 2-D tangent-plane basis.

    Parameters
    ----------
    K : array-like, shape (2,)
    vertices : ndarray, shape (n, 3)

    Returns
    -------
    res : ndarray, shape (n, 2, 2)
        ``res[i, :, 0]`` and ``res[i, :, 1]`` are the two principal directions
        at vertex ``vertices[i]`` (κ_min first, κ_max second).
    """
    n = vertices.shape[0]
    res = np.zeros((n, 2, 2), dtype=float)
    for i in range(n):
        u1, u2 = compute_principal_directions(
            K, vertices[i, 0], vertices[i, 1])
        res[i, :, 0] = u1
        res[i, :, 1] = u2
    return res


def compute_all_principal_directions_3D(K, vertices):
    """Compute principal directions for all vertices of a quadric, in 3-D.

    Parameters
    ----------
    K : array-like, shape (2,)
    vertices : ndarray, shape (n, 3)

    Returns
    -------
    res : ndarray, shape (n, 3, 2)
        ``res[i, :, 0]`` and ``res[i, :, 1]`` are the two 3-D principal
        directions at vertex ``vertices[i]`` (κ_min first, κ_max second).
    """
    n = vertices.shape[0]
    res = np.zeros((n, 3, 2), dtype=float)
    for i in range(n):
        u1, u2 = compute_principal_directions(
            K, vertices[i, 0], vertices[i, 1])
        e1, e2 = compute_local_basis(K, vertices[i, 0], vertices[i, 1])
        res[i, :, 0] = (u1[0] * e1 + u1[1] * e2).ravel()
        res[i, :, 1] = (u2[0] * e1 + u2[1] * e2).ravel()
    return res
