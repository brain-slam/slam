"""
Texture representation for surface meshes.

A :class:`TextureND` stores one or more scalar (or vector) maps defined at
every vertex of a mesh.  The underlying data array has shape
``(n_textures, n_vertices)`` for 1-D textures and
``(n_textures, n_vertices, k)`` for k-D textures.

Typical usage
-------------
>>> import numpy as np
>>> from slam.texture import TextureND
>>> tex = TextureND(np.arange(10, dtype=float))
>>> tex.shape
(1, 10)
>>> tex.min(), tex.max()
(0.0, 9.0)
"""

import numpy as np
import slam.utils as sutl


class TextureND:
    """Texture data for a surface mesh.

    Parameters
    ----------
    darray : array-like or None
        Texture data.  Wrapped in ``np.atleast_2d`` so that a 1-D array of
        shape ``(n,)`` becomes ``(1, n)``.
    process : bool
        If *True*, replace NaN / Inf values with 0 on construction.
    metadata : dict or None
        Arbitrary key/value pairs stored with the texture.
    **kwargs
        Extra keyword arguments stored in ``_kwargs``.
    """

    def __init__(self, darray=None, process=True, metadata=None, **kwargs):
        if darray is None:
            self.darray = None
            self.dtype = None
            self.shape = None
            self.is_empty = True
        else:
            self.darray = np.atleast_2d(np.asanyarray(darray))
            self.dtype = self.darray.dtype
            self.shape = self.darray.shape
            self.is_empty = False

        # Store metadata
        self.metadata = {}
        if isinstance(metadata, dict):
            self.metadata.update(metadata)

        # process will remove NaN and Inf values
        if process:
            self.process()

        self._kwargs = kwargs

    # ------------------------------------------------------------------
    # String representation
    # ------------------------------------------------------------------

    def __repr__(self):
        if self.is_empty:
            return "TextureND(empty)"
        return (
            f"TextureND(shape={self.shape}, dtype={self.dtype}, "
            f"min={self.min():.6g}, max={self.max():.6g})"
        )

    __str__ = __repr__

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------

    def process(self):
        """Replace NaN / Inf values with 0.

        Returns
        -------
        self : TextureND
        """
        if self.is_empty:
            return self
        self.remove_infinite_values()
        self.metadata["processed"] = True
        return self

    def remove_infinite_values(self):
        """Replace non-finite values (NaN, ±Inf) with 0 in-place."""
        if self.is_empty:
            return
        darray = self.darray.copy()
        darray[~np.isfinite(darray)] = 0
        self.update_darray(darray)

    # ------------------------------------------------------------------
    # Mutation helpers
    # ------------------------------------------------------------------

    def update_darray(self, darray):
        """Replace the underlying data array.

        The new array is wrapped in ``np.atleast_2d`` to match the
        ``(n_textures, n_vertices[, k])`` convention.

        Parameters
        ----------
        darray : array-like
            New texture data.

        Returns
        -------
        self : TextureND
        """
        self.darray = np.atleast_2d(np.asanyarray(darray))
        self.dtype = self.darray.dtype
        self.shape = self.darray.shape
        self.is_empty = False
        return self

    def copy(self):
        """Return a deep copy of this texture.

        Returns
        -------
        copied : TextureND
        """
        copied = TextureND(process=False)
        if not self.is_empty:
            copied.update_darray(self.darray.copy())
        copied.metadata = self.metadata.copy()
        copied._kwargs = self._kwargs.copy()
        return copied

    # ------------------------------------------------------------------
    # Aggregates
    # ------------------------------------------------------------------

    def min(self):
        """Minimum value across all data."""
        return self.darray.min()

    def max(self):
        """Maximum value across all data."""
        return self.darray.max()

    def mean(self):
        """Mean value across all data."""
        return self.darray.mean()

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    def z_score_filtering(self, z_thresh=3):
        """Clamp outliers whose z-score exceeds *z_thresh*.

        Outlier values are replaced by the maximum non-outlier value.

        Parameters
        ----------
        z_thresh : float
            Z-score threshold.
        """
        self.darray = sutl.z_score_filtering(self.darray, z_thresh)
        self.metadata["z_score_filtered"] = True
        self.metadata["z_score_threshold"] = z_thresh

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------

    def extremum(self, mesh):
        """Return an array marking local extrema of the first texture layer.

        A vertex is a local maximum (+1) if its value exceeds every
        neighbour's value; a local minimum (-1) if it is below every
        neighbour's value; otherwise 0.

        Uses vectorised NumPy operations for efficiency.

        Parameters
        ----------
        mesh : trimesh.Trimesh
            The mesh whose vertex neighbourhood defines adjacency.

        Returns
        -------
        extrema : ndarray, shape same as *self.darray*
            Array with values in {-1, 0, +1}.
        """
        neigh = mesh.vertex_neighbors
        tex0 = self.darray[0]  # shape (n_vertices,)
        extrema = np.zeros_like(self.darray)

        for vertex, neigh_verts in enumerate(neigh):
            if len(neigh_verts) == 0:
                continue
            neigh_vals = tex0[neigh_verts]
            val = tex0[vertex]
            if val < neigh_vals.min():
                extrema[0, vertex] = -1
            elif val > neigh_vals.max():
                extrema[0, vertex] = 1

        return extrema
