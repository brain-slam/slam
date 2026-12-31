"""
.. _example_registration:

=====================================
Mesh registration with ICP in slam
=====================================

Iterative Closest Point (ICP) is a classic algorithm for aligning two meshes
by minimising the distance between corresponding surface points.  Here it is
provided by ``trimesh.registration.mesh_other``.

.. note::
   ICP registration requires the optional ``rtree`` package::

       pip install rtree

This example shows:

1. Loading two unregistered meshes and measuring pre-ICP misalignment.
2. Running ICP to estimate the rigid transformation.
3. Applying the transformation and measuring post-ICP alignment.
4. Decomposing the estimated transformation matrix.
5. Visualisation of before / after registration with Plotly.
"""

# Authors: Guillaume Auzias <guillaume.auzias@univ-amu.fr>

# License: MIT
# sphinx_gallery_thumbnail_number = 2

# %%
###############################################################################
# Part 1 – Load meshes and measure pre-ICP misalignment
###############################################################################
import numpy as np
import plotly.graph_objects as go
from scipy.spatial import KDTree

import trimesh
import slam.io as sio
import slam.plot as splt

mesh_1 = sio.load_mesh("../examples/data/example_mesh.gii")
mesh_2 = sio.load_mesh("../examples/data/example_mesh_2.gii")

print(f"mesh_1: {mesh_1.vertices.shape[0]} vertices, "
      f"centroid={mesh_1.centroid.round(1)}")
print(f"mesh_2: {mesh_2.vertices.shape[0]} vertices, "
      f"centroid={mesh_2.centroid.round(1)}")

kd1 = KDTree(mesh_1.vertices)
pre_dists, _ = kd1.query(mesh_2.vertices)
print(f"\nPre-ICP nearest-vertex distances:")
print(f"  mean : {pre_dists.mean():.3f} mm")
print(f"  max  : {pre_dists.max():.3f} mm")
print(f"  std  : {pre_dists.std():.3f} mm")

# %%
###############################################################################
# Part 2 – ICP registration
###############################################################################
# mesh_other aligns mesh_2 to mesh_1 (target).
# Returns the (4, 4) homogeneous transformation matrix and final cost.
transf_mat, cost = trimesh.registration.mesh_other(
    mesh_2, mesh_1, samples=500, scale=False, icp_first=10, icp_final=100
)
print(f"\nICP result:")
print(f"  Final cost (mean squared error): {cost:.6f}")
print(f"\n  Transformation matrix:\n{transf_mat.round(4)}")

# %%
###############################################################################
# Part 3 – Apply transform and measure post-ICP alignment
###############################################################################
mesh_2_reg = mesh_2.copy()
mesh_2_reg.apply_transform(transf_mat)

post_dists, _ = kd1.query(mesh_2_reg.vertices)
print(f"\nPost-ICP nearest-vertex distances:")
print(f"  mean : {post_dists.mean():.3f} mm")
print(f"  max  : {post_dists.max():.3f} mm")
print(f"  std  : {post_dists.std():.3f} mm")
print(f"\n  Reduction in mean distance: "
      f"{(1 - post_dists.mean() / pre_dists.mean()) * 100:.1f} %")

# %%
###############################################################################
# Part 4 – Decompose the estimated transformation
###############################################################################
# The (3, 3) rotation sub-matrix and translation vector
R = transf_mat[:3, :3]
t = transf_mat[:3, 3]

# Rotation angle from the trace of R: angle = arccos((trace(R)-1)/2)
angle_rad = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
print(f"\nTransformation decomposition:")
print(f"  Rotation angle : {np.degrees(angle_rad):.2f}°")
print(f"  Translation    : {t.round(2)} mm  "
      f"(norm={np.linalg.norm(t):.2f} mm)")

# %%
###############################################################################
# Part 5 – Visualisation
###############################################################################

def _joint_texture(m1, m2):
    """Colour array: mesh_1 vertices = 10, mesh_2 vertices = 1."""
    tex = np.ones(m1.vertices.shape[0] + m2.vertices.shape[0])
    tex[: m1.vertices.shape[0]] = 10
    return tex

# Fig 1: before registration
joint_before = mesh_1 + mesh_2
fig1 = splt.plot_mesh(
    mesh_data={"vertices": joint_before.vertices, "faces": joint_before.faces,
               "title": "Before ICP registration"},
    intensity_data={"values": _joint_texture(mesh_1, mesh_2), "mode": "vertex"},
)
fig1.show()
fig1

# %%
# Fig 2: after registration
joint_after = mesh_1 + mesh_2_reg
fig2 = splt.plot_mesh(
    mesh_data={"vertices": joint_after.vertices, "faces": joint_after.faces,
               "title": "After ICP registration"},
    intensity_data={"values": _joint_texture(mesh_1, mesh_2_reg), "mode": "vertex"},
)
fig2.show()
fig2

# %%
# Fig 3: per-vertex distance map on mesh_2 after registration
fig3 = splt.plot_mesh(
    mesh_data={"vertices": mesh_2_reg.vertices, "faces": mesh_2_reg.faces,
               "title": "Post-ICP nearest-vertex distance to mesh_1 (mm)"},
    intensity_data={"values": post_dists, "mode": "vertex"},
    display_settings={"colorbar_label": "Distance (mm)"},
)
fig3.show()
fig3

# %%
# Fig 4: pre / post distance distributions
fig4 = go.Figure()
fig4.add_trace(go.Histogram(
    x=pre_dists, nbinsx=60, opacity=0.6,
    marker_color="crimson", name="Pre-ICP",
))
fig4.add_trace(go.Histogram(
    x=post_dists, nbinsx=60, opacity=0.6,
    marker_color="steelblue", name="Post-ICP",
))
fig4.update_layout(
    barmode="overlay",
    title_text="Nearest-vertex distance distribution: before vs after ICP",
    xaxis_title="Distance to mesh_1 (mm)",
    yaxis_title="Vertex count",
    height=380,
)
fig4.show()
fig4
