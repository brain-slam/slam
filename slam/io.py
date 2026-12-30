"""
I/O helpers for SLAM: load and save meshes and textures in GIFTI and
FreeSurfer formats.

Supported formats
-----------------
* GIFTI (.gii)      – ``load_mesh``, ``write_mesh``,
                      ``load_texture``, ``write_texture``
* FreeSurfer binary – ``load_fs_mesh``, ``load_fs_texture``
"""

import os

import numpy as np
import nibabel as nb
import trimesh

from slam import texture


# ---------------------------------------------------------------------------
# Mesh I/O
# ---------------------------------------------------------------------------

def load_mesh(gifti_file):
    """Load a GIFTI mesh file and return a :class:`trimesh.Trimesh` object.

    Parameters
    ----------
    gifti_file : str
        Path to a GIFTI surface file (.gii).

    Returns
    -------
    trimesh.Trimesh
        Mesh with ``metadata["filename"]`` set to *gifti_file*.

    Raises
    ------
    FileNotFoundError
        If *gifti_file* does not exist.
    ValueError
        If *gifti_file* cannot be parsed as a GIFTI mesh (missing POINTSET
        or TRIANGLE arrays).
    """
    if not os.path.isfile(gifti_file):
        raise FileNotFoundError(
            f"Mesh file not found: {gifti_file!r}")
    try:
        g = nb.load(gifti_file)
        coords = g.get_arrays_from_intent(
            nb.nifti1.intent_codes["NIFTI_INTENT_POINTSET"])[0].data
        faces = g.get_arrays_from_intent(
            nb.nifti1.intent_codes["NIFTI_INTENT_TRIANGLE"])[0].data
    except Exception as exc:
        raise ValueError(
            f"Could not parse {gifti_file!r} as a GIFTI mesh: {exc}"
        ) from exc
    metadata = dict(g.meta)
    metadata["filename"] = gifti_file
    return trimesh.Trimesh(
        faces=faces, vertices=coords, metadata=metadata, process=False
    )


def load_fs_mesh(mgh_file):
    """Load a FreeSurfer binary surface file and return a
    :class:`trimesh.Trimesh` object.

    Parameters
    ----------
    mgh_file : str
        Path to a FreeSurfer surface file (e.g. ``lh.white``).

    Returns
    -------
    trimesh.Trimesh
        Mesh with ``metadata["filename"]`` set to *mgh_file*.

    Raises
    ------
    FileNotFoundError
        If *mgh_file* does not exist.
    ValueError
        If *mgh_file* cannot be parsed as a FreeSurfer surface.
    """
    if not os.path.isfile(mgh_file):
        raise FileNotFoundError(
            f"Mesh file not found: {mgh_file!r}")
    try:
        coords, faces, meta = nb.freesurfer.io.read_geometry(
            mgh_file, read_metadata=True)
    except Exception as exc:
        raise ValueError(
            f"Could not parse {mgh_file!r} as a FreeSurfer surface: {exc}"
        ) from exc
    metadata = dict(meta)
    metadata["filename"] = mgh_file
    return trimesh.Trimesh(
        faces=faces, vertices=coords, metadata=metadata, process=False
    )


def write_mesh(mesh, gifti_file):
    """Write a :class:`trimesh.Trimesh` to a GIFTI file.

    Vertex coordinates are stored as ``float32``; face indices are stored
    as ``int32`` (required by the GIFTI specification).

    Parameters
    ----------
    mesh : trimesh.Trimesh
    gifti_file : str
        Destination path (should end with ``.gii``).
    """
    carray = nb.gifti.GiftiDataArray(
        mesh.vertices.astype(np.float32),
        intent="NIFTI_INTENT_POINTSET",
    )
    tarray = nb.gifti.GiftiDataArray(
        mesh.faces.astype(np.int32),
        intent="NIFTI_INTENT_TRIANGLE",
    )
    img = nb.gifti.GiftiImage(darrays=[carray, tarray])
    nb.save(img, gifti_file)


# ---------------------------------------------------------------------------
# Texture I/O
# ---------------------------------------------------------------------------

def load_texture(gifti_file):
    """Load a GIFTI texture file and return a
    :class:`slam.texture.TextureND` object.

    All data arrays in the file are concatenated along axis 0, so a file
    with *k* arrays of length *n* produces a ``(k, n)`` darray.

    Parameters
    ----------
    gifti_file : str
        Path to a GIFTI functional/label file (.gii).

    Returns
    -------
    slam.texture.TextureND

    Raises
    ------
    FileNotFoundError
        If *gifti_file* does not exist.
    ValueError
        If *gifti_file* cannot be parsed as a GIFTI texture.
    """
    if not os.path.isfile(gifti_file):
        raise FileNotFoundError(
            f"Texture file not found: {gifti_file!r}")
    try:
        nb_texture = nb.load(gifti_file)
        cat_darrays = [d.data for d in nb_texture.darrays]
    except Exception as exc:
        raise ValueError(
            f"Could not parse {gifti_file!r} as a GIFTI texture: {exc}"
        ) from exc
    return texture.TextureND(
        darray=np.array(cat_darrays),
        metadata=dict(nb_texture.meta),
    )


def load_fs_texture(mgh_file):
    """Load a FreeSurfer morphometry file and return a
    :class:`slam.texture.TextureND` object.

    Parameters
    ----------
    mgh_file : str
        Path to a FreeSurfer morphometry file (e.g. ``lh.curv``).

    Returns
    -------
    slam.texture.TextureND

    Raises
    ------
    FileNotFoundError
        If *mgh_file* does not exist.
    ValueError
        If *mgh_file* cannot be parsed as a FreeSurfer morphometry file.
    """
    if not os.path.isfile(mgh_file):
        raise FileNotFoundError(
            f"Texture file not found: {mgh_file!r}")
    try:
        data_array = nb.freesurfer.io.read_morph_data(mgh_file)
    except Exception as exc:
        raise ValueError(
            f"Could not parse {mgh_file!r} as a FreeSurfer texture: {exc}"
        ) from exc
    return texture.TextureND(
        darray=np.array([data_array]),
        metadata={"filename": mgh_file},
    )


def write_texture(tex, gifti_file):
    """Write a :class:`slam.texture.TextureND` to a GIFTI file.

    Each row of ``tex.darray`` becomes one ``GiftiDataArray`` with intent
    ``NIFTI_INTENT_NONE``.  Values are stored as ``float32``.

    Parameters
    ----------
    tex : slam.texture.TextureND
    gifti_file : str
        Destination path (should end with ``.gii``).

    Notes
    -----
    Metadata stored in ``tex.metadata`` is not written to the file.
    """
    darrays_list = [
        nb.gifti.GiftiDataArray(
            d.astype(np.float32),
            intent="NIFTI_INTENT_NONE",
        )
        for d in tex.darray
    ]
    out_texture_gii = nb.gifti.GiftiImage(darrays=darrays_list)
    nb.save(out_texture_gii, gifti_file)
