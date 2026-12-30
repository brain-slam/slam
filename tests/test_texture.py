"""
Unit tests for slam/texture.py.
"""

import unittest
import numpy as np
import trimesh

from slam.texture import TextureND


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_sphere(subdivisions=1):
    return trimesh.creation.icosphere(subdivisions=subdivisions)


def _make_tex(n=20, seed=0):
    rng = np.random.default_rng(seed)
    return TextureND(rng.standard_normal(n))


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

class TestConstruction(unittest.TestCase):

    def test_empty_construction(self):
        tex = TextureND()
        self.assertTrue(tex.is_empty)
        self.assertIsNone(tex.darray)
        self.assertIsNone(tex.dtype)
        self.assertIsNone(tex.shape)

    def test_1d_wrapped_to_2d(self):
        arr = np.ones(10)
        tex = TextureND(arr)
        self.assertEqual(tex.darray.shape, (1, 10))
        self.assertFalse(tex.is_empty)

    def test_2d_preserved(self):
        arr = np.ones((3, 10))
        tex = TextureND(arr)
        self.assertEqual(tex.darray.shape, (3, 10))

    def test_dtype_preserved(self):
        arr = np.arange(5, dtype=np.float32)
        tex = TextureND(arr)
        self.assertEqual(tex.dtype, np.float32)

    def test_metadata_stored(self):
        tex = TextureND(np.ones(5), metadata={"source": "test"})
        self.assertEqual(tex.metadata["source"], "test")

    def test_metadata_non_dict_ignored(self):
        tex = TextureND(np.ones(5), metadata="bad")
        self.assertNotIn("bad", tex.metadata)

    def test_process_false_skips_cleaning(self):
        arr = np.array([1.0, np.nan, 3.0])
        tex = TextureND(arr, process=False)
        # NaN should still be there
        self.assertTrue(np.any(np.isnan(tex.darray)))

    def test_is_empty_false_after_data(self):
        tex = TextureND(np.zeros(5))
        self.assertFalse(tex.is_empty)


# ---------------------------------------------------------------------------
# process / remove_infinite_values
# ---------------------------------------------------------------------------

class TestProcess(unittest.TestCase):

    def test_nan_replaced_by_zero(self):
        arr = np.array([1.0, np.nan, 3.0])
        tex = TextureND(arr)
        self.assertTrue(np.all(np.isfinite(tex.darray)))
        self.assertEqual(tex.darray[0, 1], 0.0)

    def test_inf_replaced_by_zero(self):
        arr = np.array([1.0, np.inf, -np.inf])
        tex = TextureND(arr)
        np.testing.assert_array_equal(tex.darray[0], [1.0, 0.0, 0.0])

    def test_process_returns_self(self):
        tex = TextureND(np.ones(5), process=False)
        result = tex.process()
        self.assertIs(result, tex)

    def test_process_on_empty_returns_self(self):
        tex = TextureND()
        result = tex.process()
        self.assertIs(result, tex)

    def test_process_sets_metadata_flag(self):
        tex = TextureND(np.ones(5))
        self.assertTrue(tex.metadata.get("processed"))

    def test_remove_infinite_on_empty_no_crash(self):
        tex = TextureND()
        tex.remove_infinite_values()  # should not raise


# ---------------------------------------------------------------------------
# update_darray
# ---------------------------------------------------------------------------

class TestUpdateDarray(unittest.TestCase):

    def test_shape_updated(self):
        tex = TextureND()
        tex.update_darray(np.zeros((4, 1)))
        self.assertEqual(tex.shape, (4, 1))

    def test_1d_wrapped(self):
        tex = TextureND()
        tex.update_darray(np.arange(5))
        self.assertEqual(tex.darray.shape, (1, 5))

    def test_is_empty_cleared(self):
        tex = TextureND()
        self.assertTrue(tex.is_empty)
        tex.update_darray(np.ones(3))
        self.assertFalse(tex.is_empty)

    def test_dtype_updated(self):
        tex = TextureND(np.ones(5, dtype=np.float64))
        tex.update_darray(np.ones(5, dtype=np.int32))
        self.assertEqual(tex.dtype, np.int32)

    def test_returns_self(self):
        tex = TextureND()
        result = tex.update_darray(np.zeros(3))
        self.assertIs(result, tex)


# ---------------------------------------------------------------------------
# copy
# ---------------------------------------------------------------------------

class TestCopy(unittest.TestCase):

    def test_copy_is_independent(self):
        tex = TextureND(np.ones(5))
        copied = tex.copy()
        copied.darray[0, 0] = 999.0
        self.assertNotEqual(tex.darray[0, 0], 999.0)

    def test_copy_metadata_independent(self):
        tex = TextureND(np.ones(5), metadata={"a": 1})
        copied = tex.copy()
        copied.metadata["a"] = 99
        self.assertEqual(tex.metadata["a"], 1)

    def test_copy_empty_texture(self):
        tex = TextureND()
        copied = tex.copy()
        self.assertTrue(copied.is_empty)

    def test_copy_shape_preserved(self):
        tex = TextureND(np.ones((2, 10)))
        copied = tex.copy()
        self.assertEqual(copied.shape, (2, 10))


# ---------------------------------------------------------------------------
# Aggregates
# ---------------------------------------------------------------------------

class TestAggregates(unittest.TestCase):

    def setUp(self):
        self.arr = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
        self.tex = TextureND(self.arr)

    def test_min(self):
        self.assertAlmostEqual(self.tex.min(), 1.0)

    def test_max(self):
        self.assertAlmostEqual(self.tex.max(), 5.0)

    def test_mean(self):
        self.assertAlmostEqual(self.tex.mean(), 3.0)


# ---------------------------------------------------------------------------
# __repr__ / __str__
# ---------------------------------------------------------------------------

class TestRepr(unittest.TestCase):

    def test_repr_non_empty(self):
        tex = TextureND(np.array([1.0, 2.0, 3.0]))
        s = repr(tex)
        self.assertIn("shape", s)
        self.assertIn("dtype", s)
        self.assertIn("min", s)
        self.assertIn("max", s)

    def test_repr_empty(self):
        tex = TextureND()
        self.assertIn("empty", repr(tex).lower())

    def test_str_equals_repr(self):
        tex = TextureND(np.ones(5))
        self.assertEqual(str(tex), repr(tex))


# ---------------------------------------------------------------------------
# z_score_filtering
# ---------------------------------------------------------------------------

class TestZScoreFiltering(unittest.TestCase):

    def test_outliers_clamped(self):
        # Need enough samples for z-score statistics to work reliably.
        rng = np.random.default_rng(0)
        arr = rng.standard_normal(200)   # mean≈0, std≈1
        arr[0] = 100.0                   # clear outlier (z≈100)
        tex = TextureND(arr)
        tex.z_score_filtering(z_thresh=3)
        # the extreme outlier should have been clamped
        self.assertLess(tex.darray.max(), 100.0)

    def test_metadata_recorded(self):
        tex = TextureND(np.arange(10, dtype=float))
        tex.z_score_filtering(z_thresh=2)
        self.assertTrue(tex.metadata.get("z_score_filtered"))
        self.assertEqual(tex.metadata["z_score_threshold"], 2)


# ---------------------------------------------------------------------------
# extremum
# ---------------------------------------------------------------------------

class TestExtremum(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.mesh = _make_sphere(subdivisions=2)
        n = cls.mesh.vertices.shape[0]
        cls.tex = TextureND(np.zeros(n))

    def test_output_shape_matches_darray(self):
        ex = self.tex.extremum(self.mesh)
        self.assertEqual(ex.shape, self.tex.darray.shape)

    def test_values_in_minus1_0_plus1(self):
        ex = self.tex.extremum(self.mesh)
        unique = set(np.unique(ex).tolist())
        self.assertTrue(unique.issubset({-1.0, 0.0, 1.0}),
                        f"Unexpected values: {unique}")

    def test_flat_texture_has_no_extrema(self):
        """A constant texture has no local extrema."""
        ex = self.tex.extremum(self.mesh)
        self.assertEqual(np.count_nonzero(ex), 0)

    def test_single_peak_detected(self):
        """Vertex 0 set to max: must be detected as local maximum."""
        n = self.mesh.vertices.shape[0]
        arr = np.zeros(n)
        arr[0] = 1.0
        tex = TextureND(arr)
        ex = tex.extremum(self.mesh)
        self.assertEqual(ex[0, 0], 1.0)

    def test_single_pit_detected(self):
        n = self.mesh.vertices.shape[0]
        arr = np.zeros(n)
        arr[0] = -1.0
        tex = TextureND(arr)
        ex = tex.extremum(self.mesh)
        self.assertEqual(ex[0, 0], -1.0)

    def test_symmetry_maxima_minima_counts(self):
        """Random smooth texture: some maxima and some minima expected."""
        rng = np.random.default_rng(42)
        n = self.mesh.vertices.shape[0]
        tex = TextureND(rng.standard_normal(n))
        ex = tex.extremum(self.mesh)
        n_max = np.count_nonzero(ex == 1)
        n_min = np.count_nonzero(ex == -1)
        self.assertGreater(n_max, 0)
        self.assertGreater(n_min, 0)


# ---------------------------------------------------------------------------
# Integration: load from file (skipped if data not available)
# ---------------------------------------------------------------------------

class TestLoadedTexture(unittest.TestCase):

    def _load(self):
        try:
            import slam.io as sio
            mesh = sio.load_mesh("examples/data/example_mesh.gii")
            tex = sio.load_texture("examples/data/example_dpf.gii")
            return mesh, tex
        except Exception:
            self.skipTest("example data not available")

    def test_shape_matches_mesh(self):
        mesh, tex = self._load()
        n_vertices = mesh.vertices.shape[0]
        self.assertEqual(tex.darray.shape[1], n_vertices)

    def test_extremum_on_real_mesh(self):
        mesh, tex = self._load()
        ex = tex.extremum(mesh)
        self.assertEqual(ex.shape, tex.darray.shape)
        # expect at least some extrema
        self.assertGreater(np.count_nonzero(ex), 0)

    def test_copy_roundtrip(self):
        _, tex = self._load()
        copied = tex.copy()
        np.testing.assert_array_equal(tex.darray, copied.darray)
        self.assertEqual(tex.metadata, copied.metadata)


if __name__ == "__main__":
    unittest.main()
