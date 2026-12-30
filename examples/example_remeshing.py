"""
.. _example_remeshing:

=====================================
Spherical texture resampling in SLAM
=====================================

This example demonstrates cross-subject texture interpolation via shared
spherical registrations.  Given two subjects whose cortical meshes have been
registered to a common sphere, a texture (e.g. DPF*) measured on one subject
can be resampled onto the other subject's mesh by nearest-neighbour lookup on
the sphere.

Topics covered
--------------
1. Load source and target meshes with their spherical registrations.
2. Inspect the spheres and optionally normalise them.
3. Compute vertex-to-vertex correspondences between the two spheres.
4. Resample a scalar texture from source to target.
5. Quality metrics: nearest-neighbour distance distribution.
6. Visualisation: source texture, sphere correspondence, interpolated target.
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
import numpy as np

import slam.io as sio
import slam.plot as splt
import slam.remeshing as srem

# Source subject
source_mesh = sio.load_mesh("../examples/data/example_mesh.gii")
source_tex  = sio.load_texture("../examples/data/example_texture.gii")
source_sph  = sio.load_mesh("../examples/data/example_mesh_spherical.gii")

# Target subject
target_mesh = sio.load_mesh("../examples/data/example_mesh_2.gii")
target_sph  = sio.load_mesh("../examples/data/example_mesh_2_spherical.gii")

dpf_source = source_tex.darray[0]

print(f"Source mesh  : {source_mesh.vertices.shape[0]} vertices")
print(f"Target mesh  : {target_mesh.vertices.shape[0]} vertices")
print(f"Source sphere: {source_sph.vertices.shape[0]} vertices  "
      f"radius range [{np.linalg.norm(source_sph.vertices, axis=1).min():.3f}, "
      f"{np.linalg.norm(source_sph.vertices, axis=1).max():.3f}]")
print(f"Target sphere: {target_sph.vertices.shape[0]} vertices  "
      f"radius range [{np.linalg.norm(target_sph.vertices, axis=1).min():.3f}, "
      f"{np.linalg.norm(target_sph.vertices, axis=1).max():.3f}]")

# %%
###############################################################################
# Part 2 – Normalise spheres to unit radius
###############################################################################
# normalize_sphere_coords (in_place=False, default) returns a copy and
# leaves the original mesh unchanged.

source_sph_norm = srem.normalize_sphere_coords(source_sph)
target_sph_norm = srem.normalize_sphere_coords(target_sph)

r_src = np.linalg.norm(source_sph_norm.vertices, axis=1)
r_tgt = np.linalg.norm(target_sph_norm.vertices, axis=1)
print(f"\nAfter normalisation:")
print(f"  Source sphere: radius range [{r_src.min():.6f}, {r_src.max():.6f}]")
print(f"  Target sphere: radius range [{r_tgt.min():.6f}, {r_tgt.max():.6f}]")

# Confirm original meshes are unmodified
print(f"  Source sphere original radius (should differ): "
      f"{np.linalg.norm(source_sph.vertices, axis=1).mean():.3f}")

# %%
###############################################################################
# Part 3 – Vertex correspondences between source and target spheres
###############################################################################

index, distance = srem.spherical_interpolation_nearest_neighbor(
    source_sph_norm, target_sph_norm, return_distance=True)

print(f"\nNearest-neighbour correspondences:")
print(f"  n_target_vertices queried : {len(index)}")
print(f"  n_source_vertices used    : {len(np.unique(index))} "
      f"({100*len(np.unique(index))/source_sph_norm.vertices.shape[0]:.1f} % of source)")
print(f"  NN distance — min {distance.min():.4f}  "
      f"mean {distance.mean():.4f}  max {distance.max():.4f}")

# %%
###############################################################################
# Part 4 – Resample texture from source to target
###############################################################################

dpf_target = srem.texture_spherical_interpolation_nearest_neighbor(
    source_sph_norm, target_sph_norm, dpf_source)

print(f"\nInterpolated DPF* on target mesh:")
print(f"  Source DPF* range: [{dpf_source.min():.4f}, {dpf_source.max():.4f}]")
print(f"  Target DPF* range: [{dpf_target.min():.4f}, {dpf_target.max():.4f}]")

# %%
###############################################################################
# Part 5 – Quality: NN distance distribution
###############################################################################
import plotly.graph_objects as go

fig_dist = go.Figure(data=[go.Histogram(
    x=distance,
    nbinsx=40,
    histnorm="probability density",
    marker_color="steelblue",
    opacity=0.8,
    name="NN distance",
)])
fig_dist.update_layout(
    title="Nearest-neighbour distance distribution (source → target sphere)",
    xaxis_title="Euclidean distance on sphere",
    yaxis_title="Probability density",
    height=400,
)
fig_dist.show()
fig_dist

# %%
###############################################################################
# Part 6 – Visualisation
###############################################################################

def _mdata(m, title, opacity=1.0):
    return {"vertices": m.vertices, "faces": m.faces,
            "title": title, "opacity": opacity}


# Fig 1: source texture on the source mesh
fig1 = splt.plot_mesh(
    mesh_data=_mdata(source_mesh, "Source mesh – original DPF*"),
    intensity_data={"values": dpf_source, "mode": "vertex"},
    display_settings={"colorbar_label": "DPF*"},
)
fig1.show()
fig1

# %%
# Fig 2: sphere correspondences — source (black) and target (white) vertices
fig2 = splt.plot_mesh(
    mesh_data=_mdata(source_sph_norm,
                     "Source sphere (black) + Target sphere (white)"),
    intensity_data={"values": dpf_source, "mode": "vertex"},
    display_settings={"colorbar_label": "DPF*"},
)
fig2.add_trace(splt.plot_points(
    source_sph_norm.vertices,
    marker={"size": 3, "color": "black"},
))
fig2.add_trace(splt.plot_points(
    target_sph_norm.vertices,
    marker={"size": 3, "color": "white"},
))
fig2.show()
fig2

# %%
# Fig 3: interpolated texture on the target mesh
fig3 = splt.plot_mesh(
    mesh_data=_mdata(target_mesh, "Target mesh – interpolated DPF*"),
    intensity_data={"values": dpf_target, "mode": "vertex"},
    display_settings={"colorbar_label": "DPF* (interpolated)"},
)
fig3.show()
fig3
