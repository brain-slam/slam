"""
.. _example_basics:

=====================================
Basic slam / Trimesh mesh properties
=====================================

This script shows the core mesh properties and operations available in SLAM,
most of which are inherited from `Trimesh <https://trimesh.org/>`_.

Topics covered:

1. Loading a GIFTI mesh from disk.
2. Geometric properties (vertices, faces, normals, areas, volume).
3. Topological properties (Euler number, watertightness, connectivity).
4. Bounding volumes (box, oriented box, sphere, cylinder).
5. Mesh operations (subdivision, random sampling, convex hull).
6. Visualisation of key properties with Plotly.
"""

# Authors: Guillaume Auzias <guillaume.auzias@univ-amu.fr>

# License: MIT
# sphinx_gallery_thumbnail_number = 2

# %%
###############################################################################
# Part 1 – Load a mesh
###############################################################################
import numpy as np
import trimesh
import plotly.graph_objects as go

import slam.io as sio
import slam.plot as splt

mesh = sio.load_mesh("../examples/data/example_mesh.gii")
print(f"Vertices : {mesh.vertices.shape}")
print(f"Faces    : {mesh.faces.shape}")
print(f"Edges    : {mesh.edges.shape}")

# %%
###############################################################################
# Part 2 – Geometric properties
###############################################################################

print(f"\n--- Geometric properties ---")
print(f"Total surface area      : {mesh.area:.4f} mm²")
print(f"Face area range         : [{mesh.area_faces.min():.4f}, "
      f"{mesh.area_faces.max():.4f}] mm²")
print(f"Face angle range        : [{np.degrees(mesh.face_angles.min()):.1f}°, "
      f"{np.degrees(mesh.face_angles.max()):.1f}°]")

# Volume is defined only for watertight meshes
print(f"Watertight              : {mesh.is_watertight}")
if mesh.is_watertight:
    print(f"Volume                  : {mesh.volume:.4f} mm³")
    vol_ratio = mesh.volume / mesh.convex_hull.volume
    print(f"Volume / convex hull    : {vol_ratio:.4f}")

# %%
###############################################################################
# Part 3 – Topological properties
###############################################################################

print(f"\n--- Topological properties ---")
print(f"Euler number            : {mesh.euler_number}")
print(f"Vertex connectivity     : {len(mesh.vertex_neighbors)} vertex neighbor lists")
print(f"Face normals shape      : {mesh.face_normals.shape}")
print(f"Vertex normals shape    : {mesh.vertex_normals.shape}")
print(f"Coplanar facet groups   : {len(mesh.facets)}")

# %%
###############################################################################
# Part 4 – Bounding volumes
###############################################################################

print(f"\n--- Bounding volumes ---")
print(f"AABB extents            : {mesh.bounding_box.extents.round(3)}")
print(f"OBB extents             : "
      f"{mesh.bounding_box_oriented.primitive.extents.round(3)}")
print(f"Bounding sphere radius  : {mesh.bounding_sphere.primitive.radius:.4f}")
print(f"OBB volume              : {mesh.bounding_box_oriented.volume:.4f} mm³")
print(f"Cylinder volume         : {mesh.bounding_cylinder.volume:.4f} mm³")
print(f"Sphere volume           : {mesh.bounding_sphere.volume:.4f} mm³")

# %%
###############################################################################
# Part 5 – Mesh operations
###############################################################################

print(f"\n--- Mesh operations ---")

# Centre the mesh at its centre of mass
mesh_centred = mesh.copy()
mesh_centred.vertices -= mesh_centred.center_mass
print(f"Centre of mass (after centering): {mesh_centred.center_mass.round(4)}")

# Moment of inertia
print(f"Moment of inertia:\n{mesh_centred.moment_inertia.round(4)}")

# Subdivision
mesh_sub = mesh.copy()
mesh_sub = trimesh.Trimesh(*trimesh.remesh.subdivide(mesh_sub.vertices, mesh_sub.faces))
print(f"\nAfter one subdivision: {mesh_sub.vertices.shape[0]} vertices, "
      f"{mesh_sub.faces.shape[0]} faces")

# Random surface sampling
samples = mesh.sample(200)
print(f"Random surface sample: {samples.shape}")

# Convex hull
hull = mesh.convex_hull
print(f"Convex hull: {hull.vertices.shape[0]} vertices, "
      f"{hull.faces.shape[0]} faces")

# Random rotation
mesh_rot = mesh.copy()
mesh_rot.apply_transform(trimesh.transformations.random_rotation_matrix())
print(f"After random rotation, centroid: {mesh_rot.centroid.round(2)}")

# %%
###############################################################################
# Part 6 – Visualisation
###############################################################################

# Fig 1: Mesh coloured by per-face area
fig1 = splt.plot_mesh(
    mesh_data={"vertices": mesh.vertices, "faces": mesh.faces,
               "title": "Per-face area (mm²)"},
    intensity_data={"values": mesh.area_faces, "mode": "cell"},
)
fig1.show()
fig1

# %%
# Fig 2: Mesh coloured by vertex normal z-component (curvature proxy)
fig2 = splt.plot_mesh(
    mesh_data={"vertices": mesh.vertices, "faces": mesh.faces,
               "title": "Vertex normal z-component"},
    intensity_data={"values": mesh.vertex_normals[:, 2], "mode": "vertex"},
)
fig2.show()
fig2

# %%
# Fig 3: Mesh + convex hull overlay + random samples
fig3 = splt.plot_mesh(
    mesh_data={"vertices": mesh.vertices, "faces": mesh.faces,
               "opacity": 0.4, "title": "Mesh · convex hull · random samples"},
    intensity_data=None,
)
# Convex hull (wireframe style via low opacity solid)
fig3.add_trace(go.Mesh3d(
    x=hull.vertices[:, 0],
    y=hull.vertices[:, 1],
    z=hull.vertices[:, 2],
    i=hull.faces[:, 0],
    j=hull.faces[:, 1],
    k=hull.faces[:, 2],
    color="orange",
    opacity=0.15,
    name="Convex hull",
    showlegend=True,
))
# Random samples
fig3.add_trace(go.Scatter3d(
    x=samples[:, 0], y=samples[:, 1], z=samples[:, 2],
    mode="markers",
    marker=dict(size=3, color="red", opacity=0.7),
    name="Random samples (n=200)",
    showlegend=True,
))
fig3.show()
fig3

# %%
# Fig 4: Face-angle distribution histogram
all_angles = np.degrees(mesh.face_angles).ravel()
fig4 = go.Figure(go.Histogram(
    x=all_angles, nbinsx=60,
    marker_color="steelblue", opacity=0.8,
))
fig4.update_layout(
    title_text="Face angle distribution",
    xaxis_title="Angle (degrees)",
    yaxis_title="Count",
    height=350,
)
fig4.add_vline(x=60, line_dash="dash", line_color="red",
               annotation_text="60° (equilateral)", annotation_position="top right")
fig4.show()
fig4
