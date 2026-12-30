"""
.. _example_topology:

=====================================
Topology manipulation in slam
=====================================

This example demonstrates slam's topology utilities:

1. Mesh boundary detection on an open (saddle) mesh.
2. Boundary erosion with :func:`remove_mesh_boundary_faces`.
3. Texture-region boundary extraction with :func:`texture_boundary`.
4. Mesh cutting with :func:`cut_mesh`.
5. Hole filling with :func:`close_mesh`.
6. Broken-vertex detection with :func:`find_broken_vertices`.
7. Visualisation with Plotly.
"""

# Authors: Guillaume Auzias <guillaume.auzias@univ-amu.fr>

# License: MIT
# sphinx_gallery_thumbnail_number = 2

# %%
###############################################################################
# Part 1 – Open mesh: boundary detection
###############################################################################
import numpy as np
import plotly.graph_objects as go

import slam.io as sio
import slam.topology as stop
import slam.generate_parametric_surfaces as sps
import slam.plot as splt

# Saddle mesh — open (not watertight)
K = [-1, -1]
open_mesh = sps.generate_quadric(K, nstep=[5, 5])
print(f"Open mesh: {open_mesh.vertices.shape[0]} vertices, "
      f"{open_mesh.faces.shape[0]} faces, watertight={open_mesh.is_watertight}")

open_mesh_boundary = stop.mesh_boundary(open_mesh)
print(f"Number of boundary loops  : {len(open_mesh_boundary)}")
print(f"Boundary vertex count     : {[len(b) for b in open_mesh_boundary]}")

# %%
###############################################################################
# Part 2 – Boundary erosion
###############################################################################
eroded_mesh = stop.remove_mesh_boundary_faces(open_mesh, face_vertex_number=1)
print(f"\nEroded mesh: {eroded_mesh.faces.shape[0]} faces "
      f"(removed {open_mesh.faces.shape[0] - eroded_mesh.faces.shape[0]} "
      f"boundary faces)")

# %%
###############################################################################
# Part 3 – Texture boundary on a cortical mesh
###############################################################################
mesh = sio.load_mesh("../examples/data/example_mesh.gii")
# Flip for better visualisation
transfo_flip = np.array(
    [[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
mesh.apply_transform(transfo_flip)

tex_parcel = sio.load_texture("../examples/data/example_texture_parcel.gii")
parc_u = np.unique(tex_parcel.darray[0])
print(f"\nParcel texture: {len(parc_u)} unique labels: {parc_u}")

# Pick the first label; texture_boundary_vertices is fast (no path ordering)
val = int(parc_u[0])
bound_verts = stop.texture_boundary_vertices(
    tex_parcel.darray[0], val, mesh.vertex_neighbors)
print(f"Boundary vertices for label {val}: {len(bound_verts)}")

# %%
###############################################################################
# Part 4 – Cut mesh
###############################################################################
sub_meshes, labels, sub_corresp = stop.cut_mesh(mesh, tex_parcel.darray[0])
print(f"\ncut_mesh → {len(sub_meshes)} submeshes, labels: {labels}")

# Build a joint mesh coloured by part for visualisation
joint_mesh = sub_meshes[0]
joint_tex = np.zeros(sub_meshes[0].vertices.shape[0])
for ind, sm in enumerate(sub_meshes[1:], start=1):
    joint_mesh = joint_mesh + sm
    joint_tex = np.hstack([joint_tex,
                           np.full(sm.vertices.shape[0], ind)])

# %%
###############################################################################
# Part 5 – Close mesh
###############################################################################
# Cut the largest submesh and close its hole
cuted_mesh = sub_meshes[-1]
print(f"\nLargest submesh: {cuted_mesh.vertices.shape[0]} vertices, "
      f"watertight={cuted_mesh.is_watertight}")

mesh_closed, nb_verts_added = stop.close_mesh(cuted_mesh)
print(f"After closing  : {mesh_closed.vertices.shape[0]} vertices "
      f"(+{nb_verts_added}), watertight={mesh_closed.is_watertight}")

# %%
###############################################################################
# Part 6 – Broken vertices
###############################################################################
broken_closed = stop.find_broken_vertices(mesh_closed)
broken_open = stop.find_broken_vertices(open_mesh)
print(f"\nBroken vertices — closed mesh : {int(np.count_nonzero(broken_closed))}")
print(f"Broken vertices — open mesh   : {int(np.count_nonzero(broken_open))}")

# %%
###############################################################################
# Part 7 – Visualisation
###############################################################################

# Fig 1: open mesh with boundary highlighted
fig1 = splt.plot_mesh(
    mesh_data={"vertices": open_mesh.vertices, "faces": open_mesh.faces,
               "opacity": 0.5, "title": "Open mesh + boundary"},
    intensity_data=None,
)
for b in open_mesh_boundary:
    pts = open_mesh.vertices[b]
    fig1.add_trace(go.Scatter3d(
        x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
        mode="lines+markers",
        marker=dict(size=5, color="red"),
        line=dict(color="red", width=4),
        name="Boundary",
    ))
fig1.show()
fig1

# %%
# Fig 2: eroded mesh
fig2 = splt.plot_mesh(
    mesh_data={"vertices": eroded_mesh.vertices, "faces": eroded_mesh.faces,
               "opacity": 1.0, "title": "Eroded mesh (face_vertex_number=1)"},
    intensity_data=None,
)
fig2.show()
fig2

# %%
# Fig 3: parcellation texture on cortical mesh
fig3 = splt.plot_mesh(
    mesh_data={"vertices": mesh.vertices, "faces": mesh.faces,
               "title": "Parcellation texture"},
    intensity_data={"values": tex_parcel.darray[0], "mode": "vertex"},
)
fig3.show()
fig3

# %%
# Fig 4: submeshes in different colours
fig4 = splt.plot_mesh(
    mesh_data={"vertices": joint_mesh.vertices, "faces": joint_mesh.faces,
               "title": "Mesh parts in different colours"},
    intensity_data={"values": joint_tex, "mode": "vertex"},
)
fig4.show()
fig4

# %%
# Fig 5: closed submesh
fig5 = splt.plot_mesh(
    mesh_data={"vertices": mesh_closed.vertices, "faces": mesh_closed.faces,
               "title": f"Closed submesh (watertight={mesh_closed.is_watertight})"},
    intensity_data=None,
)
fig5.show()
fig5

# %%
# Fig 6: broken vertices on closed mesh
fig6 = splt.plot_mesh(
    mesh_data={"vertices": mesh_closed.vertices, "faces": mesh_closed.faces,
               "title": "Broken vertices — closed mesh"},
    intensity_data={"values": broken_closed, "mode": "vertex"},
)
fig6.show()
fig6
