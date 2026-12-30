"""
.. _example_geodesics:

=====================================
Geodesic distances in SLAM
=====================================

This example demonstrates the geodesic distance methods available in SLAM,
all powered by ``potpourri3d`` (heat method, Crane et al. 2013):

1. **Graph geodesic** (:func:`slam.geodesics.shortest_path`) – shortest path
   along mesh edges via Dijkstra (NetworkX).  Returns the actual vertex path
   but is constrained to edges, so it slightly overestimates the true surface
   geodesic.

2. **Heat-method geodesic** (:func:`slam.geodesics.compute_gdist`,
   :class:`slam.geodesics.MeshGeodesicSolver`) – approximate surface geodesic.
   The solver factorises the mesh Laplacian once; subsequent per-source
   queries cost only milliseconds.  Accuracy is typically within 1–3 % of
   the exact geodesic.

3. **Local sparse geodesic matrix** (:func:`slam.geodesics.local_gdist_matrix`)
   – approximate geodesic distances for all vertex pairs within a maximum
   distance.  One heat-method solve is run per vertex; the result is
   thresholded and symmetrised.

Topics covered
--------------
1. Graph geodesic path between two cortical vertices.
2. Single-source distance map (compute_gdist / MeshGeodesicSolver).
3. Solver reuse for repeated queries: speed benchmark.
4. Heat-method accuracy validation on a sphere (analytic ground truth).
5. Multi-source distance map.
6. Local geodesic distance matrix (sparse).
7. Graph vs surface geodesic comparison.
8. Visualisation.
"""

# Authors: Guillaume Auzias <guillaume.auzias@univ-amu.fr>
# License: MIT
# sphinx_gallery_thumbnail_number = 2

# %%
###############################################################################
# Part 1 – Imports and mesh loading
###############################################################################
import numpy as np

import slam.geodesics as sg
import slam.io as sio
import slam.plot as splt

mesh = sio.load_mesh("../examples/data/example_mesh.gii")
n_vert = mesh.vertices.shape[0]
n_face = mesh.faces.shape[0]
print(f"Mesh: {n_vert} vertices, {n_face} faces")
print(f"Edge lengths — mean {mesh.edges_unique_length.mean():.2f} mm  "
      f"min {mesh.edges_unique_length.min():.2f} mm  "
      f"max {mesh.edges_unique_length.max():.2f} mm")

# %%
###############################################################################
# Part 2 – Graph geodesic: shortest path along mesh edges
###############################################################################

src, tgt = 416, 1000
path = sg.shortest_path(mesh, src, tgt)
path_len = sum(
    np.linalg.norm(mesh.vertices[path[i + 1]] - mesh.vertices[path[i]])
    for i in range(len(path) - 1)
)
print(f"\nGraph geodesic path: vertex {src} → vertex {tgt}")
print(f"  Path length (vertices)       : {len(path)}")
print(f"  Path length (mm, graph)      : {path_len:.4f}")

# %%
###############################################################################
# Part 3 – Surface geodesic distance map from a single source
###############################################################################

d_from_src = sg.compute_gdist(mesh, src)

print(f"\nGeodesic distance map from vertex {src}:")
print(f"  min  {d_from_src.min():.4f} mm  (should be 0 at source)")
print(f"  mean {d_from_src.mean():.4f} mm")
print(f"  max  {d_from_src.max():.4f} mm")

# Surface geodesic at the target vertex
d_geo_to_tgt = float(sg.compute_gdist(mesh, src, tgt)[0])
print(f"\nSurface geodesic {src} → {tgt} : {d_geo_to_tgt:.4f} mm")
print(f"Graph   geodesic {src} → {tgt} : {path_len:.4f} mm")
print(f"Ratio graph/surface             : {path_len / d_geo_to_tgt:.4f}  "
      f"(graph ≥ surface; ratio → 1 on dense meshes)")

# %%
###############################################################################
# Part 4 – MeshGeodesicSolver: solver reuse and speed benchmark
###############################################################################
# Building the solver once and reusing it for many queries is much faster
# than calling compute_gdist() (which rebuilds the solver each time).

import time

solver = sg.MeshGeodesicSolver(mesh)

# Build cost is paid once
n_queries = 20
t0 = time.time()
for i in range(n_queries):
    _ = solver.compute_distance(i * 50)
t_reuse = time.time() - t0

t0 = time.time()
for i in range(n_queries):
    _ = sg.compute_gdist(mesh, i * 50)   # rebuilds solver each time
t_rebuild = time.time() - t0

print(f"\nSpeed benchmark ({n_queries} single-source queries):")
print(f"  MeshGeodesicSolver (reuse): {t_reuse*1000:.1f} ms "
      f"({t_reuse/n_queries*1000:.1f} ms/query)")
print(f"  compute_gdist (rebuild)   : {t_rebuild*1000:.1f} ms "
      f"({t_rebuild/n_queries*1000:.1f} ms/query)")
print(f"  Speedup: {t_rebuild/t_reuse:.1f}×")

# %%
###############################################################################
# Part 4b – Heat-method accuracy validation on a sphere
###############################################################################
# On a sphere, the exact geodesic distance from the north pole is the
# great-circle angle (arccos of the dot product with the pole direction).
# We use this analytic ground truth to quantify heat-method accuracy.

import trimesh as _trimesh

sphere = _trimesh.creation.icosphere(subdivisions=4, radius=1.0)
pole_idx = int(np.argmax(sphere.vertices[:, 2]))
d_sphere = sg.compute_gdist(sphere, pole_idx)
d_analytic = np.arccos(np.clip(sphere.vertices[:, 2], -1.0, 1.0))
mask = d_analytic > 0.01
rel_err_sphere = np.abs(d_sphere[mask] - d_analytic[mask]) / d_analytic[mask]
print(f"\nHeat-method accuracy on unit icosphere (subdivisions=4):")
print(f"  Mean relative error : {rel_err_sphere.mean()*100:.2f} %")
print(f"  Max  relative error : {rel_err_sphere.max()*100:.2f} %")

# %%
###############################################################################
# Part 5 – Geodesic distance from multiple sources
###############################################################################
# Distances are computed from the nearest source to each vertex.

rng = np.random.default_rng(42)
sources = rng.integers(0, n_vert, size=5).tolist()
print(f"\nMultiple sources: {sources}")

d_multi = np.maximum(sg.compute_gdist(mesh, sources), 0.0)   # clamp heat-method noise
print(f"  min  {d_multi.min():.4f} mm  (at a source vertex, should be 0)")
print(f"  mean {d_multi.mean():.4f} mm")
print(f"  max  {d_multi.max():.4f} mm")

# %%
###############################################################################
# Part 6 – Local geodesic distance matrix (sparse)
###############################################################################

max_geodist = 10.0   # mm
G = sg.local_gdist_matrix(mesh, max_geodist)

n_entries = G.nnz // 2   # symmetric matrix
mean_neighbours = n_entries / n_vert
print(f"\nLocal geodesic matrix (max_geodist = {max_geodist} mm):")
print(f"  Shape        : {G.shape}")
print(f"  Non-zeros    : {G.nnz}  ({n_entries} unique pairs)")
print(f"  Mean neighbours within {max_geodist} mm: {mean_neighbours:.1f}")
print(f"  Max distance in matrix: {G.data.max():.4f} mm")

# %%
###############################################################################
# Part 7 – Comparison: graph vs surface geodesic across many vertex pairs
###############################################################################
# Sample random vertex pairs and compare the two geodesic estimates.

rng2 = np.random.default_rng(7)
n_pairs = 50
pairs = rng2.integers(0, n_vert, size=(n_pairs, 2))
pairs = pairs[pairs[:, 0] != pairs[:, 1]]  # remove self-pairs

graph_dists, surface_dists = [], []
for s, t in pairs[:20]:
    s, t = int(s), int(t)
    path_st = sg.shortest_path(mesh, s, t)
    gd = sum(
        np.linalg.norm(mesh.vertices[path_st[i + 1]] - mesh.vertices[path_st[i]])
        for i in range(len(path_st) - 1)
    )
    sd = float(sg.compute_gdist(mesh, s, t)[0])
    graph_dists.append(gd)
    surface_dists.append(sd)

graph_dists = np.array(graph_dists)
surface_dists = np.array(surface_dists)
ratios = graph_dists / surface_dists

print(f"\nGraph vs surface geodesic over {len(pairs[:20])} random pairs:")
print(f"  Mean graph distance   : {graph_dists.mean():.4f} mm")
print(f"  Mean surface distance : {surface_dists.mean():.4f} mm")
print(f"  Mean ratio (graph/surface): {ratios.mean():.4f}  "
      f"(always ≥ 1; closer to 1 on dense meshes)")

# %%
###############################################################################
# Part 8 – Visualisation
###############################################################################

def _mesh_data(m, title):
    return {"vertices": m.vertices, "faces": m.faces, "title": title}


# Fig 1: geodesic distance map from vertex 0
fig1 = splt.plot_mesh(
    mesh_data=_mesh_data(mesh, f"Geodesic distance from vertex {src}"),
    intensity_data={"values": d_from_src, "mode": "vertex"},
    display_settings={"colorbar_label": "Geodesic distance (mm)"},
)
# Overlay the graph-geodesic path as a polyline
path_coords = mesh.vertices[path]
import plotly.graph_objects as go
fig1.add_trace(go.Scatter3d(
    x=path_coords[:, 0], y=path_coords[:, 1], z=path_coords[:, 2],
    mode="lines",
    line=dict(color="red", width=4),
    name=f"Graph path ({len(path)} vertices)",
))
fig1.show()
fig1

# %%
# Fig 2: geodesic distance map from multiple sources
fig2 = splt.plot_mesh(
    mesh_data=_mesh_data(mesh,
                         f"Geodesic distance from {len(sources)} sources"),
    intensity_data={"values": d_multi, "mode": "vertex"},
    display_settings={"colorbar_label": "Geodesic distance (mm)"},
)
# Mark source vertices
source_coords = mesh.vertices[sources]
fig2.add_trace(go.Scatter3d(
    x=source_coords[:, 0], y=source_coords[:, 1], z=source_coords[:, 2],
    mode="markers",
    marker=dict(size=8, color="red", symbol="diamond"),
    name="Sources",
))
fig2.show()
fig2

# %%
# Fig 3: graph vs surface geodesic scatter plot
d_max = max(surface_dists.max(), graph_dists.max())
fig3 = go.Figure(data=[
    go.Scatter(
        x=surface_dists, y=graph_dists,
        mode="markers",
        marker=dict(color="steelblue", size=7, opacity=0.8),
        name="vertex pairs",
    ),
    go.Scatter(
        x=[0, d_max], y=[0, d_max],
        mode="lines",
        line=dict(color="red", dash="dash"),
        name="y = x (perfect agreement)",
    ),
])
fig3.update_layout(
    title="Graph geodesic vs surface geodesic distance",
    xaxis_title="Surface geodesic (mm)",
    yaxis_title="Graph geodesic (mm)",
)
fig3.show()
fig3
