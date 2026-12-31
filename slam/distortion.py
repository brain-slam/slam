"""
Elementwise distortion measures between two topologically compatible meshes.

All functions compare a *source* mesh (mesh1) with a *target* mesh (mesh2)
that share the same face connectivity and ordering.  Typical use cases are:

* Mapping distortion — quantify how much a spherical or flat parameterisation
  deforms areas, angles or edge lengths relative to the original surface.
* Registration quality — measure per-element discrepancies after ICP or
  non-rigid alignment.

Functions
---------
angle_difference(mesh1, mesh2)
    Per-corner angle difference (F × 3), in radians.
area_difference(mesh1, mesh2)
    Per-face area difference (F,), in the same units² as the input.
edge_length_difference(mesh1, mesh2)
    Per-unique-edge length difference (E,), in the same units as the input.

.. note::
   All three functions assume that face (and edge) *i* in mesh1 corresponds
   to face (and edge) *i* in mesh2.  Meshes produced by different tools or
   after vertex reordering may give numerically non-zero distortions even for
   geometrically identical surfaces.
"""


def _check_compatible(mesh1, mesh2, check_edges=False):
    """
    Raise ValueError if mesh1 and mesh2 have incompatible topology for
    elementwise distortion comparison.

    :param mesh1: trimesh object
    :param mesh2: trimesh object
    :param check_edges: if True, also verify unique-edge count matches
    :raises ValueError: when face or edge counts differ
    """
    if mesh1.faces.shape != mesh2.faces.shape:
        raise ValueError(
            f"mesh1 and mesh2 must have the same number of faces "
            f"(got {mesh1.faces.shape[0]} vs {mesh2.faces.shape[0]}). "
            "Distortion functions require meshes with identical topology."
        )
    if check_edges:
        n1 = mesh1.edges_unique_length.shape[0]
        n2 = mesh2.edges_unique_length.shape[0]
        if n1 != n2:
            raise ValueError(
                f"mesh1 and mesh2 must have the same number of unique edges "
                f"(got {n1} vs {n2}). "
                "Distortion functions require meshes with identical topology."
            )


def angle_difference(mesh1, mesh2):
    """
    Compute the per-corner angle difference between mesh1 and mesh2.

    Returns an (F, 3) array where entry [f, c] is the difference of the
    c-th angle of face f between the two meshes.

    **Assumption:** both meshes must have the same number of faces *and* the
    same face ordering, i.e. face i in mesh1 corresponds to face i in mesh2.
    If the meshes share the same connectivity but were produced by different
    tools (e.g. after an I/O round-trip that reorders vertices), the result
    may be numerically non-zero even for geometrically identical meshes.

    :param mesh1: trimesh object
    :param mesh2: trimesh object — must have the same face count and ordering
    :return: (F, 3) numpy array of angle differences in radians
    :raises ValueError: if mesh1 and mesh2 have different face counts
    """
    _check_compatible(mesh1, mesh2)
    return mesh1.face_angles - mesh2.face_angles


def area_difference(mesh1, mesh2):
    """
    Compute the per-face area difference between mesh1 and mesh2.

    Returns an (F,) array where entry [f] is the area of face f in mesh1
    minus the area of face f in mesh2.

    **Assumption:** both meshes must have the same face count and ordering
    (see angle_difference for details).

    :param mesh1: trimesh object
    :param mesh2: trimesh object — must have the same face count and ordering
    :return: (F,) numpy array of area differences
    :raises ValueError: if mesh1 and mesh2 have different face counts
    """
    _check_compatible(mesh1, mesh2)
    return mesh1.area_faces - mesh2.area_faces


def edge_length_difference(mesh1, mesh2):
    """
    Compute the per-edge length difference between mesh1 and mesh2.

    Returns an (E,) array where entry [e] is the length of unique edge e in
    mesh1 minus the length of unique edge e in mesh2.

    **Assumption:** both meshes must have the same unique-edge count and the
    same edge ordering (i.e. trimesh's canonical unique-edge ordering must
    agree between the two meshes). Meshes with the same connectivity but
    different vertex orderings may produce wrong results silently.

    :param mesh1: trimesh object
    :param mesh2: trimesh object — must have the same edge topology
    :return: (E,) numpy array of edge-length differences
    :raises ValueError: if mesh1 and mesh2 have different unique-edge counts
    """
    _check_compatible(mesh1, mesh2, check_edges=True)
    return mesh1.edges_unique_length - mesh2.edges_unique_length
