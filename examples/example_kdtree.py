"""
.. _example_kdtree:

=====================================
KD-tree nearest-vertex queries in slam
=====================================

A KD-tree is a space-partitioning data structure that allows very fast
nearest-neighbour lookups.  Trimesh exposes one at ``mesh.kdtree``,
built over the mesh vertices.

This example shows:

1. Single-point and multi-point nearest-vertex queries.
2. k-nearest-neighbour queries (k > 1).
3. All vertices within a given radius.
4. Closest vertex on a second mesh (mesh-to-mesh correspondence).
5. Visualisation of query results with Plotly.
"""

# Authors:
# Guillaume Auzias <guillaume.auzias@univ-amu.fr>
# Julien Barrès <julien.barres@etu.univ-amu.fr>

# License: BSD (3-clause)
# sphinx_gallery_thumbnail_number = 2

# %%
###############################################################################
# Part 1 – Load mesh and basic nearest-vertex query
###############################################################################
import numpy as np
import plotly.graph_objects as go

import slam.io as sio
import slam.plot as splt

mesh = sio.load_mesh("../examples/data/example_mesh.gii")
print(f"Mesh: {mesh.vertices.shape[0]} vertices, {mesh.faces.shape[0]} faces")

# KD-tree is built lazily by Trimesh the first time it is accessed
kd = mesh.kdtree

# Single query point — closest vertex to the mesh centroid
query_pt = mesh.centroid
dist, idx = kd.query([query_pt])
print(f"\nQuery point (centroid): {query_pt.round(2)}")
print(f"Nearest vertex index  : {idx[0]}")
print(f"Nearest vertex coords : {mesh.vertices[idx[0]].round(2)}")
print(f"Distance              : {dist[0]:.4f} mm")

# %%
###############################################################################
# Part 2 – Multi-point query
###############################################################################
query_pts = np.array([
    [0.0,  0.0, 0.0],
    [0.0,  0.0, 1.0],
    mesh.centroid,
    mesh.vertices[0],       # an exact vertex — distance should be 0
])

dists, idxs = kd.query(query_pts)
print("\nMulti-point query results:")
print(f"{'Query':>6}  {'Index':>7}  {'Distance (mm)':>14}")
for i, (d, ix) in enumerate(zip(dists, idxs)):
    print(f"{i:>6}  {ix:>7}  {d:>14.4f}")

# %%
###############################################################################
# Part 3 – k-nearest neighbours (k > 1)
###############################################################################
k = 5
query_pt_k = mesh.centroid
dists_k, idxs_k = kd.query([query_pt_k], k=k)
dists_k, idxs_k = dists_k[0], idxs_k[0]   # unwrap single-query result

print(f"\n{k} nearest vertices to the centroid:")
for rank, (d, ix) in enumerate(zip(dists_k, idxs_k), start=1):
    print(f"  rank {rank}: vertex {ix:5d}  dist={d:.4f} mm  "
          f"coords={mesh.vertices[ix].round(2)}")

# %%
###############################################################################
# Part 4 – All vertices within a radius
###############################################################################
radius = 3.0   # mm
centre = mesh.centroid
# query_ball_point returns a list of arrays (one per query point)
neighbours = kd.query_ball_point([centre], r=radius)[0]
print(f"\nVertices within {radius} mm of centroid: {len(neighbours)}")

# %%
###############################################################################
# Part 5 – Mesh-to-mesh closest-vertex correspondence
###############################################################################
# Build a slightly jittered copy of the mesh to simulate a second mesh
rng = np.random.default_rng(42)
mesh2_vertices = mesh.vertices + rng.standard_normal(mesh.vertices.shape) * 0.5
import trimesh
mesh2 = trimesh.Trimesh(vertices=mesh2_vertices, faces=mesh.faces, process=False)

# For every vertex on mesh2, find the closest vertex on mesh (original)
dists_m2m, idxs_m2m = kd.query(mesh2.vertices)
print(f"\nMesh-to-mesh correspondence (jitter ±0.5 mm):")
print(f"  Mean distance  : {dists_m2m.mean():.4f} mm")
print(f"  Max distance   : {dists_m2m.max():.4f} mm")
print(f"  Std deviation  : {dists_m2m.std():.4f} mm")

# %%
###############################################################################
# Part 6 – Visualisation
###############################################################################

# Fig 1: mesh + nearest vertex to centroid + k-NN ring
fig1 = splt.plot_mesh(
    mesh_data={"vertices": mesh.vertices, "faces": mesh.faces,
               "opacity": 0.4, "title": "KD-tree queries on the cortical mesh"},
    intensity_data=None,
)
# Query point (centroid)
fig1.add_trace(go.Scatter3d(
    x=[centre[0]], y=[centre[1]], z=[centre[2]],
    mode="markers",
    marker=dict(size=8, color="black", symbol="cross"),
    name="Query: centroid",
))
# Nearest single vertex
nv = mesh.vertices[idx[0]]
fig1.add_trace(go.Scatter3d(
    x=[nv[0]], y=[nv[1]], z=[nv[2]],
    mode="markers",
    marker=dict(size=8, color="red", symbol="diamond"),
    name="Nearest vertex",
))
# k-NN ring
knn_pts = mesh.vertices[idxs_k]
fig1.add_trace(go.Scatter3d(
    x=knn_pts[:, 0], y=knn_pts[:, 1], z=knn_pts[:, 2],
    mode="markers",
    marker=dict(size=6, color="orange", symbol="circle"),
    name=f"k={k} nearest vertices",
))
# Radius ball
ball_pts = mesh.vertices[neighbours]
fig1.add_trace(go.Scatter3d(
    x=ball_pts[:, 0], y=ball_pts[:, 1], z=ball_pts[:, 2],
    mode="markers",
    marker=dict(size=4, color="blue", opacity=0.6),
    name=f"Within {radius} mm ({len(neighbours)} vertices)",
))
fig1.show()
fig1

# %%
# Fig 2: mesh-to-mesh distance map
fig2 = splt.plot_mesh(
    mesh_data={"vertices": mesh2.vertices, "faces": mesh2.faces,
               "title": "Mesh-to-mesh nearest-vertex distance (mm)"},
    intensity_data={"values": dists_m2m, "mode": "vertex"},
)
fig2.show()
fig2

# %%
# Fig 3: histogram of mesh-to-mesh distances
fig3 = go.Figure(go.Histogram(
    x=dists_m2m, nbinsx=50,
    marker_color="steelblue", opacity=0.8,
))
fig3.update_layout(
    title_text="Mesh-to-mesh nearest-vertex distance distribution",
    xaxis_title="Distance (mm)",
    yaxis_title="Vertex count",
    height=350,
)
fig3.show()
fig3
