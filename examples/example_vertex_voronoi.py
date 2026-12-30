"""
.. _example_vertex_voronoi:

=====================================
Vertex Voronoi area in SLAM
=====================================

The Voronoi area of a vertex is the portion of the mesh surface "belonging"
to that vertex, as defined by the mixed-area construction of

    Meyer, M., Desbrun, M., Schröder, P., & Barr, A. (2002).
    Discrete differential-geometry operators for triangulated 2-manifolds.
    *Visualization and Mathematics*, 1–26.

For an **acute** triangle the Voronoi cell of vertex *i* is the intersection
of the triangle with its circumscribed circle, giving the cotangent formula::

    A_vor(i) = (1/8) * Σ_j ( cot(α_j) |e_{ij}|² )

where the sum is over the two edges incident to *i*, and α_j is the angle
opposite to that edge.

For **obtuse** triangles the circumcenter falls outside the triangle, so the
mixed-area correction applies:

* Vertex at the obtuse angle   → face_area / 2
* Other vertices of the face   → face_area / 4

The key invariant is::

    Σ_i  A_vor(i)  =  total mesh area

This example covers:

1. Computing and verifying Voronoi areas on a real mesh.
2. Validating the area-sum invariant across mesh types.
3. Analysing the distribution of Voronoi areas.
4. Visualising the Voronoi texture on the mesh surface.
"""

# Authors:
# Guillaume Auzias <guillaume.auzias@univ-amu.fr>
# Julien Barrès <julien.barres@etu.univ-amu.fr>

# License: MIT
# sphinx_gallery_thumbnail_number = 2

# %%
###############################################################################
# Part 1 – Imports and data loading
###############################################################################
import warnings

import numpy as np
import trimesh

import slam.io as sio
import slam.plot as splt
import slam.vertex_voronoi as svv

mesh_file = "../examples/data/example_mesh.gii"
mesh = sio.load_mesh(mesh_file)
n_vert = mesh.vertices.shape[0]
n_face = mesh.faces.shape[0]
print(f"Mesh: {n_vert} vertices, {n_face} faces")
print(f"Total mesh area: {mesh.area:.4f} mm²")

# %%
###############################################################################
# Part 2 – Compute vertex Voronoi areas
###############################################################################
# verbose=True emits a UserWarning with the percentage of obtuse faces instead
# of printing to stdout.

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    vert_vor = svv.vertex_voronoi(mesh, verbose=True)

for warning in w:
    print(f"[{warning.category.__name__}] {warning.message}")

print(f"\nVoronoi areas: shape {vert_vor.shape}  dtype {vert_vor.dtype}")
print(f"  min  {vert_vor.min():.4f} mm²")
print(f"  mean {vert_vor.mean():.4f} mm²  (= area / n_vert = "
      f"{mesh.area / n_vert:.4f} mm²)")
print(f"  max  {vert_vor.max():.4f} mm²")
print(f"  std  {vert_vor.std():.4f} mm²")

# %%
###############################################################################
# Part 3 – Area-sum invariant check
###############################################################################
# The sum of all vertex Voronoi areas must equal the total mesh area.

sum_vor = vert_vor.sum()
abs_err = abs(sum_vor - mesh.area)
rel_err = 100 * abs_err / mesh.area

print(f"\nΣ Voronoi areas = {sum_vor:.6f} mm²")
print(f"Mesh area       = {mesh.area:.6f} mm²")
print(f"Absolute error  = {abs_err:.2e} mm²")
print(f"Relative error  = {rel_err:.4e} %")
assert rel_err < 0.001, f"Area-sum invariant violated: rel_err = {rel_err:.2e} %"
print("✓ Area-sum invariant holds")

# %%
###############################################################################
# Part 4 – Cross-mesh validation
###############################################################################
# Verify the invariant on meshes of different types and resolutions.

print("\n--- Cross-mesh validation ---")
print(f"  {'Mesh type':<30} {'n_vert':>7} {'rel_err (%)':>14}")

test_meshes = {
    "icosphere (sub=2)": trimesh.creation.icosphere(subdivisions=2),
    "icosphere (sub=3)": trimesh.creation.icosphere(subdivisions=3),
    "icosphere (sub=4)": trimesh.creation.icosphere(subdivisions=4),
    "example_mesh.gii": mesh,
}
for name, m in test_meshes.items():
    vv = svv.vertex_voronoi(m)
    err = 100 * abs(vv.sum() - m.area) / m.area
    print(f"  {name:<30} {m.vertices.shape[0]:>7}  {err:>13.4e}")

# %%
###############################################################################
# Part 5 – Distribution analysis
###############################################################################
# On a regular icosphere all Voronoi areas should be nearly equal.
# On a real cortical mesh the distribution reflects local geometry:
# small areas near high-curvature regions, large areas near flat gyri.

import plotly.graph_objects as go
from plotly.subplots import make_subplots

sphere = trimesh.creation.icosphere(subdivisions=4)
vv_sphere = svv.vertex_voronoi(sphere)

fig_dist = make_subplots(
    rows=1, cols=2,
    subplot_titles=[
        "Regular icosphere (subdivisions=4)",
        "Real cortical mesh (example_mesh.gii)",
    ],
)
fig_dist.add_trace(
    go.Histogram(x=vv_sphere, nbinsx=20,
                 histnorm="probability density",
                 marker_color="steelblue", opacity=0.75,
                 name="icosphere"),
    row=1, col=1,
)
fig_dist.add_trace(
    go.Histogram(x=vert_vor, nbinsx=30,
                 histnorm="probability density",
                 marker_color="darkorange", opacity=0.75,
                 name="cortical mesh"),
    row=1, col=2,
)
fig_dist.update_xaxes(title_text="Voronoi area (mm²)", row=1, col=1)
fig_dist.update_xaxes(title_text="Voronoi area (mm²)", row=1, col=2)
fig_dist.update_yaxes(title_text="Probability density", row=1, col=1)
fig_dist.update_layout(
    title_text="Distribution of vertex Voronoi areas",
    showlegend=False, height=400,
)
fig_dist.show()
fig_dist

# %%
###############################################################################
# Part 6 – 3-D visualisation
###############################################################################

fig = splt.plot_mesh(
    mesh_data={
        "vertices": mesh.vertices,
        "faces": mesh.faces,
        "title": "Vertex Voronoi area (mm²)",
    },
    intensity_data={"values": vert_vor, "mode": "vertex"},
    display_settings={"colorbar_label": "Voronoi area (mm²)"},
)
fig.show()
fig
