"""
.. _example_generation_parametric_surfaces:

=========================================
Generating parametric surfaces in SLAM
=========================================

SLAM provides several parametric surface generators useful for testing
curvature estimators and other mesh-processing algorithms:

1. **Quadric** ``Z = K1 X² + K2 Y²`` — the workhorse for curvature validation.
2. **Paraboloid** ``Z = A Y²`` — a special case with K1 = 0.
3. **Hinge** — a ridge surface with a polar exponent modulation.
4. **Ellipsoid** — a general ellipsoid via convex hull of sampled points.
5. **Sphere (icosphere)** — regular subdivision of an icosahedron.
6. **Sphere (random)** — uniform random sampling of the sphere surface.

For the quadric, analytic Gaussian and mean curvatures are available for
direct comparison with numerical estimates.
"""

# Authors:
# Guillaume Auzias <guillaume.auzias@univ-amu.fr>
# Julien Barrès <julien.barres@etu.univ-amu.fr>

# License: MIT
# sphinx_gallery_thumbnail_number = 2

# %%
###############################################################################
# Part 1 – Imports
###############################################################################
import numpy as np
import slam.generate_parametric_surfaces as sgps
import slam.plot as splt

# %%
###############################################################################
# Part 2 – Quadric surface with analytic curvature
###############################################################################
# Z = K1 X² + K2 Y²
# random_sampling adds small positional noise to avoid degenerate triangulations.

K = [1, 1]
quadric = sgps.generate_quadric(
    K,
    nstep=[20, 20],
    ax=3,
    ay=1,
    random_sampling=True,
    ratio=0.3,
    random_distribution_type="gamma",
)

x = quadric.vertices[:, 0]
y = quadric.vertices[:, 1]
quadric_mean_curv = sgps.quadric_curv_mean(K)(x, y)
quadric_gauss_curv = sgps.quadric_curv_gauss(K)(x, y)

print("Quadric K = [1, 1]")
print(f"  Vertices : {quadric.vertices.shape[0]}")
print(f"  Faces    : {quadric.faces.shape[0]}")
print(f"  Analytic mean curvature  range: "
      f"[{quadric_mean_curv.min():.4f}, {quadric_mean_curv.max():.4f}]")
print(f"  Analytic Gauss curvature range: "
      f"[{quadric_gauss_curv.min():.4f}, {quadric_gauss_curv.max():.4f}]")

# %%
###############################################################################
# Part 3 – All three random distribution types
###############################################################################
# Verify that all three noise distributions produce valid meshes.

for dist in ("gaussian", "gamma", "uniform"):
    m = sgps.generate_quadric(
        [1, 2], nstep=[15, 15], random_sampling=True,
        random_distribution_type=dist,
    )
    print(f"  {dist:<10} : {m.vertices.shape[0]} vertices, "
          f"{m.faces.shape[0]} faces")

# %%
###############################################################################
# Part 4 – Hinge surface
###############################################################################

hinge_regular = sgps.generate_hinge(n_hinge=3, n_step=50, regularity="regular")
hinge_irreg = sgps.generate_hinge(n_hinge=4, n_step=50, regularity="irregular")
print(f"\nHinge (regular)   : {hinge_regular.vertices.shape[0]} vertices")
print(f"Hinge (irregular) : {hinge_irreg.vertices.shape[0]} vertices")

# %%
###############################################################################
# Part 5 – Spheres: icosphere vs random sampling
###############################################################################

radius = 4.0
sphere_regular = sgps.generate_sphere_icosahedron(subdivisions=3, radius=radius)
sphere_random = sgps.generate_sphere_random_sampling(
    vertex_number=sphere_regular.vertices.shape[0], radius=radius
)

analytical_vol = (4 / 3) * np.pi * radius ** 3
print(f"\nSphere radius = {radius}")
print(f"  Analytical volume : {analytical_vol:.4f}")
print(f"  Icosphere   volume: {sphere_regular.volume:.4f}  "
      f"(error {sphere_regular.volume - analytical_vol:+.4f})")
print(f"  Random      volume: {sphere_random.volume:.4f}  "
      f"(error {sphere_random.volume - analytical_vol:+.4f})")

# Vertex-to-sphere-surface RMSE
r_reg = np.linalg.norm(sphere_regular.vertices, axis=1)
r_rnd = np.linalg.norm(sphere_random.vertices, axis=1)
print(f"  Icosphere vertex-to-surface RMSE: "
      f"{np.sqrt(np.mean((r_reg - radius)**2)):.2e}")
print(f"  Random    vertex-to-surface RMSE: "
      f"{np.sqrt(np.mean((r_rnd - radius)**2)):.2e}")

# %%
###############################################################################
# Part 6 – Ellipsoid
###############################################################################

ellips = sgps.generate_ellipsoid(a=2, b=1, nstep=50, random_sampling=True)
print(f"\nEllipsoid (a=2, b=1): {ellips.vertices.shape[0]} vertices, "
      f"{ellips.faces.shape[0]} faces")

# %%
###############################################################################
# Part 7 – Analytic curvature: Weingarten map and principal directions
###############################################################################

K_pd = [1, 3]
x0, y0 = 0.2, 0.4
M = sgps.compute_weingarten_map(K_pd, x0, y0)
u_min, u_max = sgps.compute_principal_directions(K_pd, x0, y0)

print(f"\nWeingarten map at ({x0}, {y0}) for K={K_pd}:")
print(f"  M =\n    {M}")
print(f"  κ_min direction: {u_min.round(4)}")
print(f"  κ_max direction: {u_max.round(4)}")
print(f"  Orthogonality check (u_min · u_max): {np.dot(u_min, u_max):.2e}")

# %%
###############################################################################
# Part 8 – Visualisation
###############################################################################

def _mesh_data(m, title):
    return {"vertices": m.vertices, "faces": m.faces, "title": title}


# Fig 1: quadric coloured by analytic mean curvature
fig1 = splt.plot_mesh(
    mesh_data=_mesh_data(quadric, "Quadric Z=X²+Y² – analytic mean curvature"),
    intensity_data={"values": quadric_mean_curv, "mode": "vertex"},
    display_settings={"colorbar_label": "Mean curvature"},
)
fig1.show()
fig1

# %%
# Fig 2: quadric coloured by analytic Gaussian curvature
fig2 = splt.plot_mesh(
    mesh_data=_mesh_data(quadric, "Quadric Z=X²+Y² – analytic Gaussian curvature"),
    intensity_data={"values": quadric_gauss_curv, "mode": "vertex"},
    display_settings={"colorbar_label": "Gaussian curvature"},
)
fig2.show()
fig2

# %%
# Fig 3: hinge surface
fig3 = splt.plot_mesh(
    mesh_data=_mesh_data(hinge_regular, "Hinge surface (regular, n_hinge=3)"),
    intensity_data={"values": hinge_regular.vertices[:, 2], "mode": "vertex"},
    display_settings={"colorbar_label": "Z"},
)
fig3.show()
fig3

# %%
# Fig 4: ellipsoid
fig4 = splt.plot_mesh(
    mesh_data=_mesh_data(ellips, "Ellipsoid (a=2, b=1)"),
    intensity_data=None,
)
fig4.show()
fig4

# %%
# Fig 5: icosphere
fig5 = splt.plot_mesh(
    mesh_data=_mesh_data(sphere_regular, f"Sphere icosphere (R={radius})"),
    intensity_data=None,
)
fig5.show()
fig5

# %%
# Fig 6: random sphere
fig6 = splt.plot_mesh(
    mesh_data=_mesh_data(sphere_random, f"Sphere random sampling (R={radius})"),
    intensity_data=None,
)
fig6.show()
fig6
