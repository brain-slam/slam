"""
.. _example_transfo_mesh:

=====================================
Mesh transformations in slam
=====================================

Trimesh exposes a full set of homogeneous (4×4) transformation matrices
through ``trimesh.transformations``.  Every transformation is applied
in-place with ``mesh.apply_transform(mat)``.

This example covers:

1. Random rotation and principal-inertia alignment.
2. Elementary rotations around X, Y, Z axes.
3. Translation.
4. Scaling (uniform and anisotropic).
5. Combining (concatenating) transformations.
6. Decomposing a matrix into scale / shear / rotation / translation.
7. Visualisation of transformation effects with Plotly.
"""

# Authors:
# Guillaume Auzias <guillaume.auzias@univ-amu.fr>
# Maxime Van Der Valk <maxime.vandervalk@univ-amu.fr>

# License: MIT
# sphinx_gallery_thumbnail_number = 2

# %%
###############################################################################
# Part 1 – Load mesh; align to principal inertia axes
###############################################################################
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import trimesh
import trimesh.transformations as ttrans
import slam.io as sio
import slam.plot as splt

mesh_orig = sio.load_mesh("../examples/data/example_mesh.gii")
print(f"Mesh: {mesh_orig.vertices.shape[0]} vertices, "
      f"centroid={mesh_orig.centroid.round(2)}")

# Align to principal inertia axes so the cortex sits consistently
mesh_aligned = mesh_orig.copy()
mesh_aligned.apply_transform(mesh_aligned.principal_inertia_transform)
print(f"After principal-inertia alignment, "
      f"centroid={mesh_aligned.centroid.round(2)}")

# %%
###############################################################################
# Part 2 – Elementary rotations around coordinate axes
###############################################################################
theta = np.pi / 6   # 30°

# Using trimesh.transformations helpers
Rx = ttrans.rotation_matrix(theta, [1, 0, 0])   # rotate about X
Ry = ttrans.rotation_matrix(theta, [0, 1, 0])   # rotate about Y
Rz = ttrans.rotation_matrix(theta, [0, 0, 1])   # rotate about Z

mesh_rx = mesh_aligned.copy()
mesh_rx.apply_transform(Rx)

mesh_ry = mesh_aligned.copy()
mesh_ry.apply_transform(Ry)

mesh_rz = mesh_aligned.copy()
mesh_rz.apply_transform(Rz)

print(f"\nRotation {np.degrees(theta):.0f}° around X: "
      f"new centroid={mesh_rx.centroid.round(2)}")
print(f"Rotation {np.degrees(theta):.0f}° around Y: "
      f"new centroid={mesh_ry.centroid.round(2)}")
print(f"Rotation {np.degrees(theta):.0f}° around Z: "
      f"new centroid={mesh_rz.centroid.round(2)}")

# %%
###############################################################################
# Part 3 – Translation
###############################################################################
T = ttrans.translation_matrix([30, 10, -5])

mesh_translated = mesh_aligned.copy()
mesh_translated.apply_transform(T)
print(f"\nTranslation [30, 10, -5]: "
      f"new centroid={mesh_translated.centroid.round(2)}")

# %%
###############################################################################
# Part 4 – Scaling (uniform and anisotropic)
###############################################################################
# Uniform scale ×2
S_uniform = np.diag([2.0, 2.0, 2.0, 1.0])
mesh_scaled2 = mesh_aligned.copy()
mesh_scaled2.apply_transform(S_uniform)
print(f"\nUniform scale ×2: "
      f"bounding box {mesh_scaled2.bounding_box.extents.round(1)}")

# Anisotropic: stretch along Z by ×1.5, squeeze X by ×0.7
S_aniso = np.diag([0.7, 1.0, 1.5, 1.0])
mesh_aniso = mesh_aligned.copy()
mesh_aniso.apply_transform(S_aniso)
print(f"Anisotropic scale (0.7, 1.0, 1.5): "
      f"bounding box {mesh_aniso.bounding_box.extents.round(1)}")

# %%
###############################################################################
# Part 5 – Composing transformations (concatenate_matrices)
###############################################################################
# Rotate 45° around Z, then translate 20 mm along X
theta45 = np.pi / 4
Rz45 = ttrans.rotation_matrix(theta45, [0, 0, 1])
T20  = ttrans.translation_matrix([20, 0, 0])

# Note: matrices compose right-to-left (last applied first)
M_composed = ttrans.concatenate_matrices(T20, Rz45)

mesh_composed = mesh_aligned.copy()
mesh_composed.apply_transform(M_composed)
print(f"\nComposed (Rz 45° then T=[20,0,0]): "
      f"centroid={mesh_composed.centroid.round(2)}")

# %%
###############################################################################
# Part 6 – Decompose a transformation matrix
###############################################################################
scale, shear, angles, translate, perspective = ttrans.decompose_matrix(M_composed)
print(f"\nDecomposition of M_composed:")
print(f"  Scale     : {np.array(scale).round(4)}")
print(f"  Translation: {np.array(translate).round(4)}")
print(f"  Euler angles (rad): {np.array(angles).round(4)}")
print(f"  Euler angles (°)  : {np.degrees(angles).round(2)}")

# Check round-trip: recompose and verify is_same_transform
M_recomposed = ttrans.compose_matrix(
    scale=scale, shear=shear, angles=angles, translate=translate)
print(f"  Round-trip OK: {ttrans.is_same_transform(M_composed, M_recomposed)}")

# %%
###############################################################################
# Part 7 – Visualisation
###############################################################################

def _mesh_trace(m, color, name, opacity=0.7):
    v, f = m.vertices, m.faces
    return go.Mesh3d(
        x=v[:, 0], y=v[:, 1], z=v[:, 2],
        i=f[:, 0], j=f[:, 1], k=f[:, 2],
        color=color, opacity=opacity, name=name,
        showlegend=True,
    )

# Fig 1: original vs principal-inertia aligned
fig1 = go.Figure()
fig1.add_trace(_mesh_trace(mesh_orig,    "steelblue", "Original",         opacity=0.5))
fig1.add_trace(_mesh_trace(mesh_aligned, "coral",     "Inertia-aligned",  opacity=0.7))
fig1.update_layout(title_text="Original vs principal-inertia alignment",
                   scene=dict(aspectmode="data"), height=450)
fig1.show()
fig1

# %%
# Fig 2: three elementary rotations (30°) of the aligned mesh
fig2 = make_subplots(
    rows=1, cols=3,
    subplot_titles=["Rx (30°)", "Ry (30°)", "Rz (30°)"],
    specs=[[{"type": "scene"}] * 3],
)
v0, f0 = mesh_aligned.vertices, mesh_aligned.faces
for col, (m_rot, label) in enumerate(
        [(mesh_rx, "Rx"), (mesh_ry, "Ry"), (mesh_rz, "Rz")], start=1):
    # reference (grey)
    fig2.add_trace(go.Mesh3d(
        x=v0[:, 0], y=v0[:, 1], z=v0[:, 2],
        i=f0[:, 0], j=f0[:, 1], k=f0[:, 2],
        color="lightgrey", opacity=0.3, showlegend=False,
    ), row=1, col=col)
    # rotated (colour)
    vr, fr = m_rot.vertices, m_rot.faces
    fig2.add_trace(go.Mesh3d(
        x=vr[:, 0], y=vr[:, 1], z=vr[:, 2],
        i=fr[:, 0], j=fr[:, 1], k=fr[:, 2],
        color="coral", opacity=0.8, name=label, showlegend=False,
    ), row=1, col=col)
fig2.update_layout(title_text="Elementary 30° rotations", height=400)
fig2.show()
fig2

# %%
# Fig 3: uniform vs anisotropic scaling (bounding-box wireframes)
def _bbox_lines(mesh, color, name):
    b = mesh.bounding_box
    corners = b.vertices
    # 12 edges of a box from 8 corners
    edges = [
        [0,1],[1,3],[3,2],[2,0],  # bottom face
        [4,5],[5,7],[7,6],[6,4],  # top face
        [0,4],[1,5],[2,6],[3,7],  # verticals
    ]
    xs, ys, zs = [], [], []
    for e in edges:
        xs += [corners[e[0],0], corners[e[1],0], None]
        ys += [corners[e[0],1], corners[e[1],1], None]
        zs += [corners[e[0],2], corners[e[1],2], None]
    return go.Scatter3d(x=xs, y=ys, z=zs, mode="lines",
                        line=dict(color=color, width=3), name=name)

fig3 = go.Figure()
fig3.add_trace(_mesh_trace(mesh_aligned, "lightgrey", "Reference",    opacity=0.3))
fig3.add_trace(_mesh_trace(mesh_scaled2, "steelblue", "Uniform ×2",   opacity=0.4))
fig3.add_trace(_mesh_trace(mesh_aniso,   "coral",     "Aniso (0.7,1,1.5)", opacity=0.4))
fig3.add_trace(_bbox_lines(mesh_aligned, "grey",      "Ref bbox"))
fig3.add_trace(_bbox_lines(mesh_scaled2, "steelblue", "Uniform bbox"))
fig3.add_trace(_bbox_lines(mesh_aniso,   "coral",     "Aniso bbox"))
fig3.update_layout(title_text="Scaling effects",
                   scene=dict(aspectmode="data"), height=450)
fig3.show()
fig3
