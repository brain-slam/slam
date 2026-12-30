"""
.. _example_texture:

=====================================
Texture manipulation in slam
=====================================

A :class:`~slam.texture.TextureND` stores one or more scalar maps defined at
every vertex of a surface mesh (shape ``(n_textures, n_vertices)``).  It
handles NaN / Inf cleaning, z-score outlier clamping, copy, and local-extremum
detection.

This example shows:

1. Loading a texture from a GIFTI file and inspecting its properties.
2. Creating a texture from a NumPy array and writing it back to disk.
3. Z-score outlier filtering.
4. Detecting local extrema (peaks and pits).
5. Visualising a texture and its extrema with Plotly.
"""

# Authors:
# Guillaume Auzias <guillaume.auzias@univ-amu.fr>
# Julien Barrès <julien.barres@etu.univ-amu.fr>

# License: MIT
# sphinx_gallery_thumbnail_number = 2

# %%
###############################################################################
# Part 1 – Load a texture from a GIFTI file
###############################################################################
import numpy as np
import plotly.graph_objects as go

import slam.io as sio
import slam.plot as splt
from slam.texture import TextureND

mesh = sio.load_mesh("../examples/data/example_mesh.gii")
tex = sio.load_texture("../examples/data/example_dpf.gii")

print(tex)                        # uses __repr__
print("Metadata :", tex.metadata)
print("Shape    :", tex.shape)
print("dtype    :", tex.dtype)
print(f"Range    : [{tex.min():.4f}, {tex.max():.4f}]")

# %%
###############################################################################
# Part 2 – Create a texture from a NumPy array and write it
###############################################################################
n_verts = mesh.vertices.shape[0]
rng = np.random.default_rng(42)
darray = rng.standard_normal((2, n_verts))   # two independent texture layers
tex2 = TextureND(darray=darray)

print("\ntex2 :", tex2)
sio.write_texture(tex2, "/tmp/example_tex2.gii")
print("Written to /tmp/example_tex2.gii")

# %%
###############################################################################
# Part 3 – Z-score outlier filtering
###############################################################################
# Inject an artificial spike then filter it out
tex_spike = tex.copy()
tex_spike.darray[0, 0] = tex_spike.darray.max() * 20   # artificial outlier
print(f"\nBefore filtering  max: {tex_spike.max():.4f}")

tex_spike.z_score_filtering(z_thresh=3)
print(f"After z-filter    max: {tex_spike.max():.4f}")
print("Metadata after filter:", {k: v for k, v in tex_spike.metadata.items()
                                   if "z_score" in k})

# %%
###############################################################################
# Part 4 – Local extrema detection
###############################################################################
extrema = tex.extremum(mesh)

n_max = int(np.count_nonzero(extrema == 1))
n_min = int(np.count_nonzero(extrema == -1))
print(f"\nLocal maxima : {n_max}")
print(f"Local minima : {n_min}")

# %%
###############################################################################
# Part 5 – Visualisation
###############################################################################

# --- Fig 1: DPF texture on the cortical mesh ---
fig1 = splt.plot_mesh(
    mesh_data={"vertices": mesh.vertices, "faces": mesh.faces,
               "opacity": 1.0, "title": "DPF texture"},
    intensity_data={"values": tex.darray[0], "mode": "vertex"},
)
fig1.update_layout(title_text="Sulcal depth (DPF)")
fig1.show()
fig1

# %%
# --- Fig 2: Local extrema overlaid on the mesh ---
ext_arr = extrema[0]  # shape (n_vertices,)

# Vertices at maxima / minima
max_verts = mesh.vertices[ext_arr == 1]
min_verts = mesh.vertices[ext_arr == -1]

fig2 = splt.plot_mesh(
    mesh_data={"vertices": mesh.vertices, "faces": mesh.faces,
               "opacity": 1.0, "title": "Local extrema"},
    intensity_data={"values": tex.darray[0], "mode": "vertex"},
)
fig2.add_trace(go.Scatter3d(
    x=max_verts[:, 0], y=max_verts[:, 1], z=max_verts[:, 2],
    mode="markers",
    marker=dict(size=5, color="red", symbol="diamond"),
    name=f"Local maxima ({n_max})",
))
fig2.add_trace(go.Scatter3d(
    x=min_verts[:, 0], y=min_verts[:, 1], z=min_verts[:, 2],
    mode="markers",
    marker=dict(size=5, color="blue", symbol="circle"),
    name=f"Local minima ({n_min})",
))
fig2.update_layout(title_text="DPF texture — local extrema")
fig2.show()
fig2

# %%
# --- Fig 3: Histogram of texture values ---
vals = tex.darray[0]
fig3 = go.Figure(go.Histogram(
    x=vals,
    nbinsx=60,
    marker_color="steelblue",
    opacity=0.8,
))
fig3.update_layout(
    title_text="Distribution of DPF values",
    xaxis_title="DPF",
    yaxis_title="Count",
    height=350,
)
fig3.show()
fig3
