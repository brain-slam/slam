"""
.. _example_screenshot_for_QC:

=====================================
Automatic screenshots for visual QC
=====================================

Generating reproducible Plotly figures programmatically is the first step
toward building an automated visual quality-control (QC) pipeline.  With
``fig.write_image()`` and ``fig.write_html()`` every figure can be saved to
disk without any manual interaction.

This example shows:

1. Plain mesh with two-sided view (lateral + medial).
2. Mesh with a texture (DPF★) and custom colorscale / colorbar.
3. Mesh with a second texture (DPF) using symmetric colour clamping.
4. Saving figures as PNG and as interactive HTML.
5. Multi-view QC montage using Plotly subplots.
"""

# Authors:
# Guillaume Auzias <guillaume.auzias@univ-amu.fr>

# License: MIT
# sphinx_gallery_thumbnail_number = 2

# %%
###############################################################################
# Part 1 – Plain mesh, two-sided view
###############################################################################
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import slam.io as sio
import slam.plot as splt

mesh = sio.load_mesh("../examples/data/example_mesh.gii")
print(f"Mesh: {mesh.vertices.shape[0]} vertices, {mesh.faces.shape[0]} faces")

mesh_data = {
    "vertices": mesh.vertices,
    "faces": mesh.faces,
    "title": "Example mesh — lateral and medial views",
}

fig1 = splt.plot_mesh(mesh_data, show_two_sides=True)
fig1.show()
fig1

# %%
###############################################################################
# Part 2 – DPF★ texture with custom colorscale and symmetric clamping
###############################################################################
tex_star = sio.load_texture("../examples/data/example_dpf_star.gii")
print(f"\nDPF★ range: [{tex_star.min():.4f}, {tex_star.max():.4f}]")

# Symmetric clamping highlights gyri/sulci boundaries
clamp = 0.01
intensity_star = {
    "values": tex_star.darray[0],
    "mode": "vertex",
    "cmin": -clamp,
    "cmax":  clamp,
}
display_star = {
    "colorscale": "RdBu_r",
    "colorbar_label": "DPF★",
}

fig2 = splt.plot_mesh(mesh_data, intensity_star, display_star, show_two_sides=True)
fig2.show()
fig2

# %%
###############################################################################
# Part 3 – DPF texture with Turbo colorscale
###############################################################################
tex_dpf = sio.load_texture("../examples/data/example_dpf.gii")
print(f"DPF   range: [{tex_dpf.min():.4f}, {tex_dpf.max():.4f}]")

intensity_dpf = {
    "values": tex_dpf.darray[0],
    "mode": "vertex",
}
display_dpf = {
    "colorscale": "Turbo",
    "colorbar_label": "DPF",
}

fig3 = splt.plot_mesh(mesh_data, intensity_dpf, display_dpf, show_two_sides=True)
fig3.show()
fig3

# %%
###############################################################################
# Part 4 – Saving figures to disk
###############################################################################
# PNG screenshot (requires kaleido: pip install kaleido)
try:
    fig2.write_image("/tmp/qc_dpf_star.png", width=1300, height=600)
    print("Saved PNG  → /tmp/qc_dpf_star.png")
except Exception as e:
    print(f"PNG export skipped ({e})")

# Interactive HTML — no extra dependency needed
fig2.write_html("/tmp/qc_dpf_star.html")
print("Saved HTML → /tmp/qc_dpf_star.html")

# %%
###############################################################################
# Part 5 – QC montage: 4-panel view using go.Mesh3d + make_subplots
###############################################################################
# Build a 2×2 montage: plain mesh | DPF★ | DPF | face-area
v, f = mesh.vertices, mesh.faces
titles = [
    "Plain mesh",
    "DPF★ (clamped ±0.01)",
    "DPF (sulcal depth)",
    "Face area (mm²)",
]
textures = [
    None,
    tex_star.darray[0],
    tex_dpf.darray[0],
    mesh.area_faces[np.repeat(np.arange(len(f)), 1)],  # per-face, re-indexed below
]

fig5 = make_subplots(
    rows=2, cols=2,
    subplot_titles=titles,
    specs=[[{"type": "scene"}, {"type": "scene"}],
           [{"type": "scene"}, {"type": "scene"}]],
    horizontal_spacing=0.02,
    vertical_spacing=0.05,
)

positions = [(1, 1), (1, 2), (2, 1), (2, 2)]
for (row, col), title, tex_vals in zip(positions, titles, textures):
    if tex_vals is None:
        trace = go.Mesh3d(
            x=v[:, 0], y=v[:, 1], z=v[:, 2],
            i=f[:, 0], j=f[:, 1], k=f[:, 2],
            color="lightsteelblue",
            opacity=1.0,
            showscale=False,
            name=title,
        )
    elif len(tex_vals) == len(f):
        # per-face texture
        trace = go.Mesh3d(
            x=v[:, 0], y=v[:, 1], z=v[:, 2],
            i=f[:, 0], j=f[:, 1], k=f[:, 2],
            intensity=tex_vals,
            intensitymode="cell",
            colorscale="Turbo",
            showscale=False,
            name=title,
        )
    else:
        # per-vertex texture
        trace = go.Mesh3d(
            x=v[:, 0], y=v[:, 1], z=v[:, 2],
            i=f[:, 0], j=f[:, 1], k=f[:, 2],
            intensity=tex_vals,
            intensitymode="vertex",
            colorscale="RdBu_r",
            showscale=False,
            name=title,
        )
    fig5.add_trace(trace, row=row, col=col)

fig5.update_layout(
    title_text="QC montage — 4-panel view",
    height=700,
    showlegend=False,
)
fig5.show()
fig5
