"""
.. _example_differential_geometry:

=========================================
Differential geometry tools in SLAM
=========================================

This example demonstrates the differential geometry tools available in SLAM:

1. **Laplacian operators** – four weight types (FEM, conformal, mean-value,
   authalic) and their structural properties.
2. **Laplacian smoothing** – heat-equation smoothing of mesh vertices and of a
   scalar texture, with optional volume preservation.
3. **Gradient computation** – vectorised gradient on triangular meshes and its
   norm, validated against an analytic reference on a sphere.
4. **Visualisation** – mesh overlays of the texture, gradient norm and
   Fiedler vector.
"""

# Authors: Guillaume Auzias <guillaume.auzias@univ-amu.fr>
# License: MIT
# sphinx_gallery_thumbnail_number = 2

# %%
###############################################################################
# Part 1 – Imports and data loading
###############################################################################
import warnings

import numpy as np
import slam.differential_geometry as sdg
import slam.io as sio
import slam.plot as splt

mesh_file = "../examples/data/example_mesh.gii"
texture_file = "../examples/data/example_texture.gii"
mesh = sio.load_mesh(mesh_file)
tex = sio.load_texture(texture_file)
dpf = np.array(tex.darray[0])

n_vert = mesh.vertices.shape[0]
n_face = mesh.faces.shape[0]
print(f"Mesh: {n_vert} vertices, {n_face} faces")
print(f"DPF range: [{dpf.min():.4f}, {dpf.max():.4f}]")


# %%
###############################################################################
# Part 2 – Laplacian operators: four weight types
###############################################################################
# ``compute_mesh_laplacian`` builds the Laplace-Beltrami matrix L and the FEM
# mass matrix B.  With ``verbose=False`` (the default) no output is printed.

print("\n--- Part 2: Laplacian operators ---")
weight_types = ["fem", "conformal", "meanvalue", "authalic"]
for wt in weight_types:
    L, B = sdg.compute_mesh_laplacian(mesh, lap_type=wt)
    # Structural diagnostics
    diag = L.diagonal()
    row_sums = np.array(L.sum(axis=1)).ravel()
    print(f"  {wt:12s}  shape={L.shape}  "
          f"diag>0: {(diag > 0).mean()*100:.1f} %  "
          f"max|row-sum|: {np.abs(row_sums).max():.2e}")

# %%
###############################################################################
# Part 3 – Laplacian eigenvectors (Fiedler vector)
###############################################################################
# The first non-trivial eigenvector (Fiedler vector) encodes the dominant
# low-frequency mode of the surface and is used in spectral shape analysis.

print("\n--- Part 3: Laplacian eigenvectors ---")
nb_vecs = 3
evecs = sdg.mesh_laplacian_eigenvectors(mesh, nb_vectors=nb_vecs)
print(f"  Eigenvectors shape: {evecs.shape}  (n_vertices × {nb_vecs})")
for k in range(nb_vecs):
    v = evecs[:, k]
    print(f"  v{k+1}: range [{v.min():.4f}, {v.max():.4f}]  "
          f"std {v.std():.4f}")

# %%
###############################################################################
# Part 4 – Mesh smoothing
###############################################################################
# ``laplacian_mesh_smoothing`` solves the heat equation on mesh vertices using
# an implicit Euler scheme.  The ``volume_preservation`` option rescales the
# smoothed mesh to preserve the original volume.

print("\n--- Part 4: mesh smoothing ---")
area_before = mesh.area
vol_before = mesh.volume

s_mesh = sdg.laplacian_mesh_smoothing(mesh, nb_iter=100, dt=0.1)
print(f"  Before: area {area_before:.2f} mm²  volume {vol_before:.2f} mm³")
print(f"  After (no preservation): "
      f"area {s_mesh.area:.2f} mm²  volume {s_mesh.volume:.2f} mm³")

s_mesh_vp = sdg.laplacian_mesh_smoothing(
    mesh, nb_iter=100, dt=0.1, volume_preservation=True)
print(f"  After (volume preserved): "
      f"area {s_mesh_vp.area:.2f} mm²  volume {s_mesh_vp.volume:.2f} mm³  "
      f"(Δvol {abs(s_mesh_vp.volume - vol_before):.4f} mm³)")

# %%
###############################################################################
# Part 5 – Texture smoothing
###############################################################################

print("\n--- Part 5: texture smoothing ---")
print(f"  DPF std before smoothing: {dpf.std():.4f}")
for nb in [1, 5, 20]:
    smoothed = sdg.laplacian_texture_smoothing(mesh, dpf, nb_iter=nb, dt=0.1)
    print(f"  nb_iter={nb:3d}: std {smoothed.std():.4f}  "
          f"(range [{smoothed.min():.4f}, {smoothed.max():.4f}])")

# %%
###############################################################################
# Part 6 – Gradient computation
###############################################################################
# ``gradient_fast`` is the vectorised per-vertex gradient.  ``triangle_gradient``
# and ``gradient`` are the original Python-loop versions; they are deprecated
# and kept only for reference.

print("\n--- Part 6: gradient ---")

grad = sdg.gradient_fast(mesh, dpf)
norm_grad = sdg.norm_gradient(mesh, dpf)

print(f"  Gradient shape:  {grad.shape}")
print(f"  ||∇ DPF||  min {norm_grad.min():.4f}  "
      f"mean {norm_grad.mean():.4f}  max {norm_grad.max():.4f}")

# Validation on the unit sphere: ∇θ should equal (cosθ cosφ, cosθ sinφ, −sinθ)
import trimesh as _trimesh

sphere = _trimesh.creation.icosphere(subdivisions=4, radius=1.0)
n = sphere.vertices.shape[0]
R = np.linalg.norm(sphere.vertices, axis=1, keepdims=True)
coords = sphere.vertices / R
theta = np.arccos(np.clip(coords[:, 2], -1., 1.))
phi = np.arctan2(coords[:, 1], coords[:, 0])

grad_theta = sdg.gradient_fast(sphere, theta)
analytic = np.column_stack([
    np.cos(theta) * np.cos(phi),
    np.cos(theta) * np.sin(phi),
    -np.sin(theta),
])
error = np.linalg.norm(grad_theta - analytic, axis=1)
print(f"\n  Sphere validation (∇θ): "
      f"mean error {error.mean():.4f}  max {error.max():.4f}")

# %%
###############################################################################
# Part 7 – Visualisation
###############################################################################

def _mesh_data(m, title, opacity=1.0):
    return {"vertices": m.vertices, "faces": m.faces,
            "title": title, "opacity": opacity}


# Fig 1: original DPF texture
fig1 = splt.plot_mesh(
    mesh_data=_mesh_data(mesh, "DPF texture"),
    intensity_data={"values": dpf, "mode": "vertex"},
    display_settings={"colorbar_label": "DPF*"},
)
fig1.show()
fig1

# %%
# Fig 2: norm of the gradient
fig2 = splt.plot_mesh(
    mesh_data=_mesh_data(mesh, "||∇ DPF||"),
    intensity_data={"values": norm_grad, "mode": "vertex"},
    display_settings={"colorbar_label": "Gradient magnitude"},
)
fig2.show()
fig2

# %%
# Fig 3: Fiedler vector (first non-trivial Laplacian eigenvector)
fiedler = evecs[:, 0]
fig3 = splt.plot_mesh(
    mesh_data=_mesh_data(mesh, "Fiedler vector"),
    intensity_data={"values": fiedler, "mode": "vertex"},
    display_settings={"colorbar_label": "v₁"},
)
fig3.show()
fig3

# %%
# Fig 4: smoothed mesh overlaid with original (semi-transparent)
# Show vertex displacement magnitude as colour on the smoothed mesh.
displacement = np.linalg.norm(s_mesh.vertices - mesh.vertices, axis=1)
fig4 = splt.plot_mesh(
    mesh_data=_mesh_data(s_mesh, "Smoothed mesh (displacement from original)"),
    intensity_data={"values": displacement, "mode": "vertex"},
    display_settings={"colorbar_label": "Displacement (mm)"},
)
fig4.show()
fig4

# %%
# Fig 5: smoothed DPF texture
smoothed_dpf = sdg.laplacian_texture_smoothing(mesh, dpf, nb_iter=20, dt=0.1)
fig5 = splt.plot_mesh(
    mesh_data=_mesh_data(mesh, "Smoothed DPF (20 iter)"),
    intensity_data={"values": smoothed_dpf, "mode": "vertex"},
    display_settings={"colorbar_label": "DPF* (smoothed)"},
)
fig5.show()
fig5
