"""
.. _example_distortion:

====================================
Mesh distortion analysis with slam
====================================

This example shows how to quantify the geometric distortion introduced by
Laplacian smoothing.  Three complementary measures are computed:

* **Angle distortion** – how much the face angles change (isometry test:
  zero for a pure scaling).
* **Area distortion** – how much the face areas change.
* **Edge-length distortion** – how much the unique edge lengths change.

Each measure is visualised as a per-vertex or per-face texture on the mesh.
"""

# Authors:
# Guillaume Auzias <guillaume.auzias@univ-amu.fr>
# Julien Barrès <julien.barres@etu.univ-amu.fr>

# License: MIT
# sphinx_gallery_thumbnail_number = 3

###############################################################################
# Imports
# -------
import numpy as np
import slam.distortion as sdst
import slam.differential_geometry as sdg
import slam.io as sio
import slam.plot as splt

###############################################################################
# Load mesh and produce a smoothed copy
# ----------------------------------------
# We load a sample surface mesh and smooth it with 50 iterations of Laplacian
# smoothing (dt=0.1). Smoothing contracts the mesh and introduces measurable
# distortion relative to the original.

mesh = sio.load_mesh("../examples/data/example_mesh.gii")
mesh_s = sdg.laplacian_mesh_smoothing(mesh, nb_iter=50, dt=0.1)

print(f"Original mesh : {mesh.vertices.shape[0]:,} vertices, "
      f"{mesh.faces.shape[0]:,} faces")
print(f"Smoothed mesh : {mesh_s.vertices.shape[0]:,} vertices, "
      f"{mesh_s.faces.shape[0]:,} faces")

###############################################################################
# Angle distortion
# ----------------
# ``angle_difference`` returns an (F, 3) array: for each face the difference
# in each of the three corner angles (in radians) between the two meshes.
# Summing the absolute values across the three corners gives a per-face
# **total angle distortion**.
#
# For a purely isometric deformation (e.g. a rigid scaling) angle differences
# are identically zero.

angle_diff = sdst.angle_difference(mesh, mesh_s)   # shape (F, 3)
face_angle_dist = np.sum(np.abs(angle_diff), axis=1)  # shape (F,)

print(f"\nAngle distortion (radians per face):")
print(f"  mean : {face_angle_dist.mean():.4f}")
print(f"  max  : {face_angle_dist.max():.4f}")
print(f"  total: {face_angle_dist.sum():.4f}")

###############################################################################
# Area distortion
# ---------------
# ``area_difference`` returns an (F,) array of signed per-face area changes.
# Smoothing contracts the mesh, so most values should be positive
# (original faces are larger than smoothed faces).

area_diff = sdst.area_difference(mesh, mesh_s)   # shape (F,)

total_area_original = np.sum(mesh.area_faces)
total_area_smoothed = np.sum(mesh_s.area_faces)
area_loss_pct = 100 * (total_area_original - total_area_smoothed) / total_area_original

print(f"\nArea distortion:")
print(f"  original total area : {total_area_original:.2f} mm²")
print(f"  smoothed total area : {total_area_smoothed:.2f} mm²")
print(f"  area loss           : {area_loss_pct:.2f} %")
print(f"  mean |diff| per face: {np.mean(np.abs(area_diff)):.4f} mm²")

###############################################################################
# Edge-length distortion
# ----------------------
# ``edge_length_difference`` returns an (E,) array of signed per-edge length
# changes.  Smoothing shortens edges, so values should mostly be positive.

edge_diff = sdst.edge_length_difference(mesh, mesh_s)   # shape (E,)

total_edge_original = np.sum(mesh.edges_unique_length)
total_edge_smoothed = np.sum(mesh_s.edges_unique_length)
edge_loss_pct = 100 * (total_edge_original - total_edge_smoothed) / total_edge_original

print(f"\nEdge-length distortion:")
print(f"  original total edge length : {total_edge_original:.2f} mm")
print(f"  smoothed total edge length : {total_edge_smoothed:.2f} mm")
print(f"  length loss                : {edge_loss_pct:.2f} %")
print(f"  mean |diff| per edge       : {np.mean(np.abs(edge_diff)):.4f} mm")

###############################################################################
# Map face-based distortion to vertices
# --------------------------------------
# Plotters typically expect per-vertex textures.  We average the per-face
# distortion values across the three vertices of each face using a simple
# accumulation.

def face_to_vertex_texture(values, faces, n_vertices):
    """Average per-face scalar values onto vertices."""
    tex = np.zeros(n_vertices)
    counts = np.zeros(n_vertices)
    for col in range(3):
        np.add.at(tex, faces[:, col], values)
        np.add.at(counts, faces[:, col], 1)
    return tex / np.maximum(counts, 1)


n_verts = mesh.vertices.shape[0]
vertex_angle_dist = face_to_vertex_texture(
    face_angle_dist, mesh.faces, n_verts)
vertex_area_dist = face_to_vertex_texture(
    np.abs(area_diff), mesh.faces, n_verts)

###############################################################################
# Visualise the original mesh (no distortion texture)
# ----------------------------------------------------

mesh_data = {
    "vertices": mesh.vertices,
    "faces": mesh.faces,
    "title": "Original mesh",
}
fig1 = splt.plot_mesh(mesh_data=mesh_data)
fig1.show()

###############################################################################
# Visualise angle distortion on the original mesh
# ------------------------------------------------
# Brighter regions have larger corner-angle changes after smoothing.

mesh_data_angle = {
    "vertices": mesh.vertices,
    "faces": mesh.faces,
    "title": "Angle distortion (rad/face, projected to vertices)",
}
intensity_angle = {
    "values": vertex_angle_dist,
    "mode": "vertex",
}
fig2 = splt.plot_mesh(mesh_data=mesh_data_angle, intensity_data=intensity_angle)
fig2.show()

###############################################################################
# Visualise area distortion on the original mesh
# -----------------------------------------------

mesh_data_area = {
    "vertices": mesh.vertices,
    "faces": mesh.faces,
    "title": "Area distortion (mm², projected to vertices)",
}
intensity_area = {
    "values": vertex_area_dist,
    "mode": "vertex",
}
fig3 = splt.plot_mesh(mesh_data=mesh_data_area, intensity_data=intensity_area)
fig3.show()

###############################################################################
# Summary table
# -------------
# A quick numerical overview of the three distortion measures.

print("\n" + "=" * 55)
print(f"{'Measure':<30} {'Mean |diff|':>12} {'Max |diff|':>12}")
print("=" * 55)
print(f"{'Angle (rad/face)':<30} "
      f"{np.mean(np.abs(angle_diff)):>12.4f} "
      f"{np.max(np.abs(angle_diff)):>12.4f}")
print(f"{'Area (mm²/face)':<30} "
      f"{np.mean(np.abs(area_diff)):>12.4f} "
      f"{np.max(np.abs(area_diff)):>12.4f}")
print(f"{'Edge length (mm/edge)':<30} "
      f"{np.mean(np.abs(edge_diff)):>12.4f} "
      f"{np.max(np.abs(edge_diff)):>12.4f}")
print("=" * 55)
