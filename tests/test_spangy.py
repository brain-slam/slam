"""
Unit tests for slam/spangy.py

Coverage
--------
Existing
  TestEigenpairs.test_spangy_eigenpairs : eigenvalue equation, Matlab comparison

Fixed / new
  Fix 1  TestFrecomposedDtype   : frecomposed is float64, not object
  Fix 2  TestSpectrumLastBand   : last band includes final coefficient
  Fix 3  TestSpectrumNlevels    : near-zero eig_val[1] raises ValueError
  Fix 4  TestEigvecNotMutated   : local_dominance_map does not mutate eig_vec
  Fix 5  TestLocalDomMapIndices : eig_vec index formula produces in-range cols

  TestSpectrum                  : basic spectrum properties
  TestLocalDominanceMap         : shape, dtype, sulci/gyri sign convention,
                                  frecomposed shape
"""

import unittest
import trimesh
import numpy as np

import slam.differential_geometry as sdg
import slam.spangy as spgy


PRECISION = 1e-6


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

def _rectangle():
    return trimesh.creation.box(extents=[1.0, 2.0, 0.5])


def _sphere(subdivisions=1):
    return trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)


def _run_full(mesh, N=20):
    eig_val, eig_vec, lap_b = spgy.eigenpairs(mesh, N)
    # Simple signal: z-coordinates
    f = mesh.vertices[:, 2]
    grouped_spectrum, group_indices, coefficients, nlevels = spgy.spectrum(
        f, lap_b, eig_vec, eig_val)
    return eig_val, eig_vec, lap_b, f, grouped_spectrum, group_indices, coefficients, nlevels


# ---------------------------------------------------------------------------
# Original eigenpairs test (kept and cleaned)
# ---------------------------------------------------------------------------

class TestEigenpairs(unittest.TestCase):

    def test_spangy_eigenpairs(self):
        """Eigenvalue equation L v = λ B v must hold to tolerance."""
        mesh = _rectangle()
        N = 5
        eig_val, eig_vec, _ = spgy.eigenpairs(mesh, N)
        lap, lap_b = sdg.compute_mesh_laplacian(mesh, lap_type='fem')
        residual = lap @ eig_vec - eig_val * (lap_b @ eig_vec)
        self.assertTrue(
            np.allclose(residual, np.zeros((mesh.vertices.shape[0], N)),
                        atol=PRECISION))

    def test_eigenvalues_matlab_reference(self):
        """Compare eigenvalues to known Matlab results for the same box."""
        mesh = _rectangle()
        eig_val, _, _ = spgy.eigenpairs(mesh, 5)
        eigVal_matlab = [1.31874474854710e-15, 1.99766647468559,
                         5.37024944254656, 7.38658922693569, 17.0853208854239]
        self.assertTrue(np.allclose(eig_val, eigVal_matlab, atol=PRECISION))

    def test_eigenvalues_non_negative(self):
        """All eigenvalues of the positive semi-definite Laplacian must be ≥ 0."""
        mesh = _sphere()
        eig_val, _, _ = spgy.eigenpairs(mesh, 10)
        self.assertTrue(np.all(eig_val >= -1e-10))

    def test_first_eigenvalue_near_zero(self):
        """Smallest eigenvalue of a connected mesh is 0 (constant function)."""
        mesh = _sphere()
        eig_val, _, _ = spgy.eigenpairs(mesh, 5)
        self.assertAlmostEqual(float(eig_val[0]), 0.0, places=8)

    def test_returns_lap_b(self):
        mesh = _sphere()
        result = spgy.eigenpairs(mesh, 5)
        self.assertEqual(len(result), 3)
        import scipy.sparse
        self.assertTrue(scipy.sparse.issparse(result[2]))


# ---------------------------------------------------------------------------
# spectrum
# ---------------------------------------------------------------------------

class TestSpectrum(unittest.TestCase):

    def setUp(self):
        self.mesh = _sphere(subdivisions=2)
        N = 30
        self.eig_val, self.eig_vec, self.lap_b = spgy.eigenpairs(self.mesh, N)
        self.f = self.mesh.vertices[:, 2]

    def test_returns_four_values(self):
        result = spgy.spectrum(self.f, self.lap_b, self.eig_vec, self.eig_val)
        self.assertEqual(len(result), 4)

    def test_grouped_spectrum_shape(self):
        gs, gi, _, nlevels = spgy.spectrum(
            self.f, self.lap_b, self.eig_vec, self.eig_val)
        self.assertEqual(gs.shape, (nlevels,))

    def test_grouped_spectrum_non_negative(self):
        gs, _, _, _ = spgy.spectrum(
            self.f, self.lap_b, self.eig_vec, self.eig_val)
        self.assertTrue(np.all(gs >= 0))

    def test_coefficients_shape(self):
        _, _, coefficients, _ = spgy.spectrum(
            self.f, self.lap_b, self.eig_vec, self.eig_val)
        self.assertEqual(coefficients.shape, (self.eig_val.shape[0],))

    def test_group_indices_shape(self):
        _, gi, _, nlevels = spgy.spectrum(
            self.f, self.lap_b, self.eig_vec, self.eig_val)
        self.assertEqual(gi.shape, (nlevels, 2))

    def test_group_indices_monotone(self):
        """Band start indices must be non-decreasing."""
        _, gi, _, _ = spgy.spectrum(
            self.f, self.lap_b, self.eig_vec, self.eig_val)
        self.assertTrue(np.all(gi[1:, 0] >= gi[:-1, 0]))

    # Fix 2 – last band off-by-one
    def test_last_band_includes_final_coefficient(self):
        """Power of last band must include the last coefficient."""
        gs, gi, coefficients, nlevels = spgy.spectrum(
            self.f, self.lap_b, self.eig_vec, self.eig_val)
        # Manually recompute last band power including the final element
        sl = slice(gi[-1, 0], gi[-1, 1] + 1)
        expected = float(np.sum(coefficients[sl] ** 2))
        self.assertAlmostEqual(float(gs[-1]), expected, places=10)

    # Fix 3 – near-zero eig_val[1]
    def test_near_zero_fiedler_raises(self):
        """eig_val[1] ≤ 0 must raise ValueError."""
        fake_eig_val = self.eig_val.copy()
        fake_eig_val[1] = 0.0
        with self.assertRaises(ValueError):
            spgy.spectrum(self.f, self.lap_b, self.eig_vec, fake_eig_val)


# ---------------------------------------------------------------------------
# Fix 1 – frecomposed dtype
# ---------------------------------------------------------------------------

class TestFrecomposedDtype(unittest.TestCase):

    def test_frecomposed_float_not_object(self):
        mesh = _sphere(subdivisions=1)
        _, _, _, f, gs, gi, coeff, nlevels = _run_full(mesh, N=15)
        _, frecomposed = spgy.local_dominance_map(coeff, f, nlevels, gi,
                                                   spgy.eigenpairs(mesh, 15)[1])
        self.assertFalse(frecomposed.dtype == object,
                         f"frecomposed.dtype={frecomposed.dtype} should be float")
        self.assertTrue(np.issubdtype(frecomposed.dtype, np.floating))


# ---------------------------------------------------------------------------
# Fix 4 – eig_vec not mutated by local_dominance_map
# ---------------------------------------------------------------------------

class TestEigvecNotMutated(unittest.TestCase):

    def test_eig_vec_unchanged(self):
        mesh = _sphere(subdivisions=1)
        eig_val, eig_vec, lap_b = spgy.eigenpairs(mesh, 15)
        f = mesh.vertices[:, 2]
        gs, gi, coeff, nlevels = spgy.spectrum(f, lap_b, eig_vec, eig_val)
        eig_vec_before = eig_vec.copy()
        spgy.local_dominance_map(coeff, f, nlevels, gi, eig_vec)
        np.testing.assert_array_equal(eig_vec, eig_vec_before)


# ---------------------------------------------------------------------------
# Fix 5 – col indices stay in range
# ---------------------------------------------------------------------------

class TestLocalDomMapIndices(unittest.TestCase):

    def test_no_index_error(self):
        """local_dominance_map must not raise IndexError."""
        mesh = _sphere(subdivisions=2)
        eig_val, eig_vec, lap_b = spgy.eigenpairs(mesh, 30)
        f = mesh.vertices[:, 2]
        gs, gi, coeff, nlevels = spgy.spectrum(f, lap_b, eig_vec, eig_val)
        try:
            loc, frec = spgy.local_dominance_map(coeff, f, nlevels, gi,
                                                  eig_vec)
        except IndexError as e:
            self.fail(f"local_dominance_map raised IndexError: {e}")


# ---------------------------------------------------------------------------
# local_dominance_map correctness
# ---------------------------------------------------------------------------

class TestLocalDominanceMap(unittest.TestCase):

    def setUp(self):
        mesh = _sphere(subdivisions=2)
        self.mesh = mesh
        N = 30
        eig_val, eig_vec, lap_b = spgy.eigenpairs(mesh, N)
        self.eig_val = eig_val
        self.eig_vec = eig_vec
        self.f = mesh.vertices[:, 2]
        gs, gi, coeff, nlevels = spgy.spectrum(
            self.f, lap_b, eig_vec, eig_val)
        self.gs = gs
        self.gi = gi
        self.coeff = coeff
        self.nlevels = nlevels
        self.loc, self.frec = spgy.local_dominance_map(
            coeff, self.f, nlevels, gi, eig_vec)

    def test_loc_dom_band_shape(self):
        self.assertEqual(self.loc.shape, self.f.shape)

    def test_frecomposed_shape(self):
        self.assertEqual(self.frec.shape,
                         (self.mesh.vertices.shape[0], self.nlevels - 1))

    def test_frecomposed_dtype_float(self):
        self.assertTrue(np.issubdtype(self.frec.dtype, np.floating))

    def test_sulci_negative_gyri_positive(self):
        """Sulci vertices (f ≤ 0) → negative band index; gyri → positive."""
        sulci_mask = self.f <= 0
        gyri_mask = self.f > 0
        if sulci_mask.any():
            self.assertTrue(np.all(self.loc[sulci_mask] <= 0))
        if gyri_mask.any():
            self.assertTrue(np.all(self.loc[gyri_mask] >= 0))

    def test_band_indices_in_range(self):
        """Band indices must be within [-(nlevels-1), nlevels-1]."""
        self.assertTrue(np.all(np.abs(self.loc) <= self.nlevels - 1))

    def test_spectrum_test_basic(self):
        """Spectrum total power (B1+) must be positive for non-trivial signal."""
        self.assertGreater(float(np.sum(self.gs[1:])), 0)


if __name__ == "__main__":
    unittest.main()
