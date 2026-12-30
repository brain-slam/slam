"""
.. _example_curvature:

==================================
Curvature estimation with slam
==================================

This example demonstrates how to estimate surface curvature on a triangular
mesh and how to validate the estimation against analytical ground truth on a
synthetic quadric surface.

Topics covered
--------------
1. **Principal curvatures** (k1, k2) on a real cortical mesh
2. **Mean curvature** (H = (k1+k2)/2) and **Gaussian curvature** (K = k1·k2)
3. **Shape index and curvedness** (Koenderink & van Doorn 1992)
4. **Estimation error** on a paraboloid with known analytical curvatures
5. **Principal direction error** — angular error of the estimated curvature
   directions against the analytical ground truth
"""

# Authors: Guillaume Auzias <guillaume.auzias@univ-amu.fr>
#          Julien Barrès <julien.barres@etu.univ-amu.fr>

# License: MIT
# sphinx_gallery_thumbnail_number = 3

###############################################################################
# Imports
# -------
import numpy as np
import trimesh.transformations as ttrans

import slam.curvature as scurv
import slam.generate_parametric_surfaces as sgps
import slam.io as sio
import slam.plot as splt
import slam.utils as ut

###############################################################################
# Part 1 — Curvature on a real cortical mesh
# ------------------------------------------
# We load an example mesh and compute the two principal curvatures k1 ≤ k2
# at every vertex using the Rusinkiewicz method.

mesh = sio.load_mesh("../examples/data/example_mesh.gii")

PrincipalCurvatures, PrincipalDir1, PrincipalDir2 = \
    scurv.curvatures_and_derivatives(mesh)

k1, k2 = PrincipalCurvatures[0, :], PrincipalCurvatures[1, :]

###############################################################################
# Derived curvature measures
# ~~~~~~~~~~~~~~~~~~~~~~~~~~

# Mean curvature: H = (k1 + k2) / 2
# Positive → convex (gyral crowns), negative → concave (sulcal fundi)
mean_curv = 0.5 * (k1 + k2)

# Gaussian curvature: K = k1 · k2
# Positive → elliptic (sphere-like), negative → hyperbolic (saddle)
gaussian_curv = k1 * k2

# Shape index ∈ [-1, 1] and curvedness ≥ 0  (Koenderink & van Doorn 1992)
# Shape index encodes local shape type independent of scale.
# Curvedness encodes magnitude of bending independent of shape type.
shapeIndex, curvedness = scurv.decompose_curvature(PrincipalCurvatures)

print("Real mesh — curvature summary")
print(f"  vertices          : {mesh.vertices.shape[0]:,}")
print(f"  mean curvature    : mean={mean_curv.mean():.3f}  "
      f"std={mean_curv.std():.3f}  range=[{mean_curv.min():.3f}, "
      f"{mean_curv.max():.3f}]")
print(f"  Gaussian curvature: mean={gaussian_curv.mean():.3f}  "
      f"std={gaussian_curv.std():.3f}")
print(f"  shape index       : mean={shapeIndex.mean():.3f}  "
      f"std={shapeIndex.std():.3f}")
print(f"  curvedness        : mean={curvedness.mean():.3f}  "
      f"std={curvedness.std():.3f}")

###############################################################################
# Part 2 — Estimation error on a synthetic quadric
# -------------------------------------------------
# We generate a paraboloid (K = [1, 0]) with known analytical curvatures and
# compare the slam estimates against them.  The paraboloid has k1=1, k2=0
# everywhere, so mean curvature H = 0.5 and Gaussian curvature K = 0.

K = [1, 0]

quadric = sgps.generate_quadric(
    K,
    nstep=[20, 20],
    ax=3,
    ay=3,
    random_sampling=False,
    ratio=0.3,
    random_distribution_type="gamma",
    equilateral=True,
)

###############################################################################
# Estimated curvatures on the quadric
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

p_curv, d1_estim, d2_estim = scurv.curvatures_and_derivatives(quadric)
k1_estim, k2_estim = p_curv[0, :], p_curv[1, :]
k_gauss_estim = k1_estim * k2_estim
k_mean_estim = 0.5 * (k1_estim + k2_estim)

###############################################################################
# Analytical curvatures on the quadric
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

k_mean_analytic = sgps.quadric_curv_mean(K)(
    quadric.vertices[:, 0], quadric.vertices[:, 1])
k_gauss_analytic = sgps.quadric_curv_gauss(K)(
    quadric.vertices[:, 0], quadric.vertices[:, 1])

k1_analytic = np.zeros(len(k_mean_analytic))
k2_analytic = np.zeros(len(k_mean_analytic))
for i in range(len(k_mean_analytic)):
    a, b = np.roots((1, -2 * k_mean_analytic[i], k_gauss_analytic[i]))
    k1_analytic[i] = min(a, b)
    k2_analytic[i] = max(a, b)

###############################################################################
# Error metrics
# ~~~~~~~~~~~~~

k_mean_abs_err = np.abs(k_mean_analytic - k_mean_estim)
k_mean_rel_err = np.abs((k_mean_analytic - k_mean_estim) / k_mean_analytic)
k1_abs_err = np.abs(k1_analytic - k1_estim)
k1_rel_err = np.abs((k1_analytic - k1_estim) / k1_analytic)

print("\nQuadric — curvature estimation error")
print(f"  {'Measure':<20} {'Mean abs':>10} {'Max abs':>10} "
      f"{'Mean rel %':>12} {'Max rel %':>12}")
print("  " + "-" * 68)
print(f"  {'K mean':<20} {k_mean_abs_err.mean():>10.4f} "
      f"{k_mean_abs_err.max():>10.4f} "
      f"{k_mean_rel_err.mean()*100:>12.2f} "
      f"{k_mean_rel_err.max()*100:>12.2f}")
print(f"  {'k1':<20} {k1_abs_err.mean():>10.4f} "
      f"{k1_abs_err.max():>10.4f} "
      f"{k1_rel_err.mean()*100:>12.2f} "
      f"{k1_rel_err.max()*100:>12.2f}")

###############################################################################
# Part 3 — Principal direction error on the paraboloid
# ----------------------------------------------------
# We compare the estimated principal curvature directions with the analytical
# ones. For K=[1,0], the analytical directions are the x and y axes.

analytical_directions = sgps.compute_all_principal_directions_3D(
    K, quadric.vertices)

# d2_estim corresponds to the direction of k1 (minimum curvature = 0, i.e. flat)
# d1_estim corresponds to the direction of k2 (maximum curvature = 1, i.e. curved)
angular_error_0, _ = ut.compare_analytic_estimated_directions(
    analytical_directions[:, :, 0], d2_estim, use_abs=True)
angular_error_0 = np.degrees(angular_error_0)

angular_error_1, _ = ut.compare_analytic_estimated_directions(
    analytical_directions[:, :, 1], d1_estim, use_abs=True)
angular_error_1 = np.degrees(angular_error_1)

pct_within_15_dir0 = 100 * np.mean(angular_error_0 < 15)
pct_within_15_dir1 = 100 * np.mean(angular_error_1 < 15)

print(f"\nQuadric — principal direction error (degrees)")
print(f"  Direction 0: mean={angular_error_0.mean():.1f}°  "
      f"max={angular_error_0.max():.1f}°  "
      f"within 15°: {pct_within_15_dir0:.1f}%")
print(f"  Direction 1: mean={angular_error_1.mean():.1f}°  "
      f"max={angular_error_1.max():.1f}°  "
      f"within 15°: {pct_within_15_dir1:.1f}%")

###############################################################################
# Visualisation — real mesh
# -------------------------

# helper so we don't repeat the dict construction five times
def _mesh_fig(vertices, faces, title, values, colorbar_label):
    return splt.plot_mesh(
        mesh_data={"vertices": vertices, "faces": faces, "title": title},
        intensity_data={"values": values, "mode": "vertex"},
        display_settings={"colorbar_label": colorbar_label},
    )


fig1 = _mesh_fig(mesh.vertices, mesh.faces,
                 "Mean curvature H = (k1+k2)/2", mean_curv, "Mean curvature")
fig1.show()

fig2 = _mesh_fig(mesh.vertices, mesh.faces,
                 "Gaussian curvature K = k1·k2", gaussian_curv,
                 "Gaussian curvature")
fig2.show()

fig3 = _mesh_fig(mesh.vertices, mesh.faces,
                 "Shape index (Koenderink 1992)", shapeIndex, "Shape index")
fig3.show()

fig4 = _mesh_fig(mesh.vertices, mesh.faces,
                 "Curvedness (Koenderink 1992)", curvedness, "Curvedness")
fig4.show()

###############################################################################
# Visualisation — quadric estimation error
# -----------------------------------------
# Apply a random rotation so the paraboloid is not seen edge-on.

quadric.apply_transform(ttrans.random_rotation_matrix())

fig5 = _mesh_fig(quadric.vertices, quadric.faces,
                 "Paraboloid — |mean curvature error|",
                 k_mean_abs_err, "|K mean error|")
fig5.show()

fig6 = _mesh_fig(quadric.vertices, quadric.faces,
                 "Paraboloid — direction 0 angular error (°)",
                 angular_error_0, "Angular error (°)")
fig6.show()

fig7 = _mesh_fig(quadric.vertices, quadric.faces,
                 "Paraboloid — direction 1 angular error (°)",
                 angular_error_1, "Angular error (°)")
fig7.show()
