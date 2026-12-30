"""
.. _example_watershed:

====================================
Sulcal pits and basins with watershed
====================================

This example demonstrates sulcal segmentation and pit extraction on a
cortical surface mesh using the watershed-by-flooding algorithm of
Auzias et al. (2015).

The algorithm operates in three stages:

1. **Feature extraction** — mean curvature, Depth Potential Function (DPF*)
   and Voronoi areas are computed at each vertex.
2. **Flooding** — vertices are visited in ascending DPF* order (deepest
   first). Each unlabelled vertex with no labelled neighbours starts a new
   basin; each vertex with neighbours from multiple basins becomes a ridge
   point between them. Basins that are close and shallow are merged.
3. **Post-processing** — small basins (area < thresh_area_perc % of total
   surface) are merged into their largest neighbour.

Reference
---------
G. Auzias, L. Brun, C. Deruelle, O. Coulon. 2015. *Deep sulcal landmarks:
algorithmic and conceptual improvements in the definition and extraction of
sulcal pits.* NeuroImage.
"""

# Authors:
# Lucile Hashimoto <lucile-hashimoto>
# Guillaume Auzias <guillaume.auzias@univ-amu.fr>

# License: MIT
# sphinx_gallery_thumbnail_number = 2

###############################################################################
# Imports
# -------
import os
import numpy as np

import slam.io as sio
import slam.plot as splt
import slam.sulcal_graph as ssg
import slam.texture as stex
import slam.watershed as swat

###############################################################################
# Load mesh
# ---------
# Optional: set ``path_to_mask`` to a binary GIFTI texture (1 = exclude,
# e.g. the cingular pole region) and ``path_to_output`` to a directory where
# derived textures will be saved.

path_to_mesh = "../examples/data/example_mesh.gii"
path_to_mask = None      # e.g. "../examples/data/example_mesh.cingular_pole.gii"
path_to_output = None    # e.g. "/tmp/watershed_output"

mesh = sio.load_mesh(path_to_mesh)
print(f"Mesh loaded: {mesh.vertices.shape[0]:,} vertices, "
      f"{mesh.faces.shape[0]:,} faces, "
      f"surface area = {mesh.area:.1f} mm²")

###############################################################################
# Threshold parameters
# --------------------
# * ``thresh_dist_perc`` — two pits closer than this percentage of the
#   mesh's characteristic length are merged (Euclidean geodesic distance).
# * ``thresh_ridge`` — two basins separated by a ridge shallower than this
#   are merged (small value → merge only very shallow ridges).
# * ``thresh_area_perc`` — basins smaller than this percentage of total
#   surface area are absorbed into their largest neighbour.

thresh_dist_perc = 10      # % of characteristic length
thresh_ridge = 0.0001      # DPF* units
thresh_area_perc = 3       # % of total surface area

###############################################################################
# Step 1 — Compute mesh features
# ------------------------------
# ``compute_mesh_features`` returns three per-vertex arrays:
#
# * ``mean_curvature`` — z-score-filtered mean curvature (k1+k2)/2
# * ``dpf_star`` — Depth Potential Function; smaller values = deeper
# * ``voronoi`` — Voronoi cell area at each vertex (used as area weights)

mean_curvature, dpf_star, voronoi = swat.compute_mesh_features(mesh)

print(f"\nMesh features computed:")
print(f"  DPF* range : [{dpf_star.min():.4f}, {dpf_star.max():.4f}]")
print(f"  Voronoi total area : {voronoi.sum():.1f} mm²  "
      f"(mesh.area = {mesh.area:.1f} mm²)")

###############################################################################
# Step 2 — Load exclusion mask
# ----------------------------
# The mask marks vertices to exclude from the flood (e.g. the cingular pole).
# If no mask file is provided, all vertices participate.

if path_to_mask is not None:
    mask = sio.load_texture(path_to_mask).darray[0]
    print(f"\nMask loaded: {int(mask.sum())} vertices excluded "
          f"({100*mask.mean():.1f}% of mesh)")
else:
    mask = None
    print("\nNo exclusion mask provided — all vertices included.")

###############################################################################
# Step 3 — Run watershed
# -----------------------

basins, ridges, adjacency = swat.watershed(
    mesh, voronoi, dpf_star,
    thresh_dist_perc, thresh_ridge, thresh_area_perc,
    mask=mask,
)

print(f"\nWatershed complete:")
print(f"  basins   : {len(basins)}")
print(f"  ridges   : {len(ridges)}")
print(f"  adjacency: {adjacency.shape}")

###############################################################################
# Step 4 — Basin and ridge statistics
# -------------------------------------

bas_area = swat.get_basins_attribute(basins, attribute='basin_area')
bas_depth = swat.get_basins_attribute(basins, attribute='pit_depth')
rid_height_min = swat.get_ridges_attribute(ridges, attribute='ridge_height_min')
rid_height_max = swat.get_ridges_attribute(ridges, attribute='ridge_height_max')
rid_length = swat.get_ridges_attribute(ridges, attribute='ridge_length')

print(f"\nBasin statistics:")
print(f"  area  (mm²) : mean={np.mean(bas_area):.1f}  "
      f"range=[{min(bas_area):.1f}, {max(bas_area):.1f}]")
print(f"  pit depth   : mean={np.mean(bas_depth):.4f}  "
      f"range=[{min(bas_depth):.4f}, {max(bas_depth):.4f}]")

print(f"\nRidge statistics:")
print(f"  min height  : mean={np.mean(rid_height_min):.4f}  "
      f"range=[{min(rid_height_min):.4f}, {max(rid_height_min):.4f}]")
print(f"  max height  : mean={np.mean(rid_height_max):.4f}  "
      f"range=[{min(rid_height_max):.4f}, {max(rid_height_max):.4f}]")
print(f"  length (vtx): mean={np.mean(rid_length):.1f}  "
      f"range=[{min(rid_length)}, {max(rid_length)}]")

###############################################################################
# Step 5 — Build textures
# -----------------------
# ``get_textures_from_dict`` returns three per-vertex arrays:
#
# * ``atex_labels``     — basin label (−1 for masked/unlabelled vertices)
# * ``atex_pits``       — 1 at the pit vertex of each basin, 0 elsewhere
# * ``atex_ridges``     — 1 at the ridge_index of each ridge, 0 elsewhere
#
# ``get_texture_boundaries_from_dict`` marks all vertices that lie on the
# boundary between two basins (the full ridge_vertices set).

atex_labels, atex_pits, atex_ridges = swat.get_textures_from_dict(
    mesh, basins, ridges)
atex_boundaries = swat.get_texture_boundaries_from_dict(mesh, ridges)

print(f"\nTextures generated:")
print(f"  basin labels : {np.unique(atex_labels)}")
print(f"  pits         : {int(atex_pits.sum())} (= {len(basins)} basins)")
print(f"  ridge points : {int(atex_ridges.sum())} (= {len(ridges)} ridges)")
print(f"  boundary vtx : {int(atex_boundaries.sum())}")

# Invariant check: no pit should coincide with a ridge point
pit_ridge_overlap = int(np.sum((atex_pits == 1) & (atex_ridges == 1)))
print(f"  pit/ridge overlap (must be 0): {pit_ridge_overlap}")

###############################################################################
# Optional — save textures to disk
# ---------------------------------

if path_to_output is not None:
    os.makedirs(path_to_output, exist_ok=True)
    pairs = [
        ("mean_curvature.gii", mean_curvature),
        ("dpf_star.gii",       dpf_star),
        ("voronoi.gii",        voronoi),
        ("basins.gii",         atex_labels.astype(np.float32)),
        ("pits.gii",           atex_pits.astype(np.float32)),
        ("ridges.gii",         atex_ridges.astype(np.float32)),
        ("boundaries.gii",     atex_boundaries.astype(np.float32)),
    ]
    for fname, data in pairs:
        tex = stex.TextureND(darray=data)
        sio.write_texture(tex, os.path.join(path_to_output, fname))
        print(f"  saved {fname}")

###############################################################################
# Visualisation — DPF* with basin boundaries and markers
# -------------------------------------------------------
# The DPF* texture is overlaid with basin boundaries (set to the minimum DPF*
# value so they appear as dark lines), pit markers (red squares) and ridge
# markers (white diamonds).

out_shift = 0.5   # shift markers outward along vertex normals for visibility

tex_dpf_bound = dpf_star.copy()
tex_dpf_bound[atex_boundaries == 1] = dpf_star.min()

pits_coords = splt.coords_outward_shift(atex_pits == 1, mesh, out_shift)
ridges_coords = splt.coords_outward_shift(atex_ridges == 1, mesh, out_shift)

trace_pits = splt.plot_points(
    pits_coords,
    marker={"size": 7, "color": "red", "symbol": "square",
            "opacity": 0.9, "line": {"color": "black", "width": 2}},
)
trace_ridges = splt.plot_points(
    ridges_coords,
    marker={"size": 6, "color": "white", "symbol": "diamond",
            "line": {"color": "black", "width": 2}},
)

fig1 = splt.plot_mesh(
    mesh_data={"vertices": mesh.vertices, "faces": mesh.faces,
               "title": "DPF* with basin boundaries, pits and ridges"},
    intensity_data={"values": tex_dpf_bound, "mode": "vertex"},
    display_settings={"colorbar_label": "DPF*"},
)
fig1.add_trace(trace_pits)
fig1.add_trace(trace_ridges)
fig1.show()

###############################################################################
# Visualisation — basin labels with boundaries
# ---------------------------------------------
# Each basin is coloured by its integer label. Boundaries are set to −1
# (shown in a contrasting colour).

tex_labels_bound = atex_labels.astype(float).copy()
tex_labels_bound[atex_boundaries == 1] = -1

fig2 = splt.plot_mesh(
    mesh_data={"vertices": mesh.vertices, "faces": mesh.faces,
               "title": "Basin labels with boundaries"},
    intensity_data={"values": tex_labels_bound, "mode": "vertex"},
    display_settings={"colorbar_label": "Basin label", "colorscale": "BrBg"},
)
fig2.add_trace(trace_pits)
fig2.add_trace(trace_ridges)
fig2.show()

###############################################################################
# Visualisation — sulcal graph overlaid on the mesh
# --------------------------------------------------
# The sulcal graph encodes inter-basin adjacency: nodes are sulcal pits,
# edges carry ridge properties (depth, height, length).

g = ssg.get_sulcal_graph(adjacency, basins, ridges)
g = ssg.add_coords_attribute(
    g, mesh,
    attribute_vert_index='pit_index',
    new_attribute_key='3dcoords',
)

fig3 = splt.plot_mesh(
    mesh_data={"vertices": mesh.vertices, "faces": mesh.faces,
               "title": "Sulcal graph (nodes = pits, edges = ridges)",
               "opacity": 0.5},
    intensity_data={"values": tex_labels_bound, "mode": "vertex"},
    display_settings={"colorbar_label": "Basin label", "colorscale": "BrBg"},
)
fig3 = splt.plot_graph_on_mesh(
    g, mesh,
    vertex_index_attribute='pit_index',
    out_shift=0.5,
    show_edge_ridge=True,
    fig=fig3,
)
fig3.show()
