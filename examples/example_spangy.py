"""
.. _example_spangy:

=====================================
SPANGY: Spectral Analysis of Gyrification
=====================================

This example demonstrates the SPANGY pipeline described in Germanaud et al.
(2012):

1. Compute the Laplace-Beltrami eigenpairs of the cortical mesh.
2. Decompose filtered mean curvature in the spectral basis.
3. Group the power spectrum into frequency bands.
4. Compute the locally dominant spectral band (sulci/gyri separately).
5. Visualise: mean curvature, power spectrum, local dominant band.
"""

# Authors: Guillaume Auzias <guillaume.auzias@univ-amu.fr>
# License: MIT
# sphinx_gallery_thumbnail_number = 2

# %%
###############################################################################
# Part 1 – Imports and mesh loading
###############################################################################
import numpy as np

import slam.curvature as scurv
import slam.io as sio
import slam.plot as splt
import slam.spangy as spgy
import slam.utils as sutl

mesh = sio.load_mesh("../examples/data/example_mesh.gii")
n_vert = mesh.vertices.shape[0]
print(f"Mesh: {n_vert} vertices, {mesh.faces.shape[0]} faces")

# %%
###############################################################################
# Part 2 – Laplace-Beltrami eigenpairs
###############################################################################
# N must be < n_vertices.  More eigenpairs = finer frequency resolution.
# On a 2328-vertex example mesh, N=500 captures the main folding pattern.

N = 500
print(f"\nComputing {N} eigenpairs ...")
eig_val, eig_vec, lap_b = spgy.eigenpairs(mesh, N)

print(f"  Eigenvalue range: [{eig_val[0]:.2e}, {eig_val[-1]:.2f}]")
print(f"  First non-zero eigenvalue (Fiedler): {eig_val[1]:.4f}")

# %%
###############################################################################
# Part 3 – Mean curvature and z-score filtering
###############################################################################

PrincipalCurvatures, _, _ = scurv.curvatures_and_derivatives(mesh)
mean_curv = 0.5 * (PrincipalCurvatures[0, :] + PrincipalCurvatures[1, :])
filt_mean_curv = sutl.z_score_filtering(np.array([mean_curv]), z_thresh=3)[0]

print(f"\nMean curvature:")
print(f"  raw   range: [{mean_curv.min():.3f}, {mean_curv.max():.3f}]")
print(f"  filt  range: [{filt_mean_curv.min():.3f}, {filt_mean_curv.max():.3f}]")
print(f"  gyri  (> 0): {(filt_mean_curv > 0).sum()} vertices")
print(f"  sulci (≤ 0): {(filt_mean_curv <= 0).sum()} vertices")

# %%
###############################################################################
# Part 4 – Whole-brain power spectrum
###############################################################################

grouped_spectrum, group_indices, coefficients, nlevels = spgy.spectrum(
    filt_mean_curv, lap_b, eig_vec, eig_val)

afp = float(np.sum(grouped_spectrum[1:]))   # Analysed Folding Power (B1 and above)

print(f"\nSpectral decomposition:")
print(f"  Number of bands (nlevels): {nlevels}")
print(f"  Analysed Folding Power (B1+): {afp:.4f}")
print(f"\n  {'Band':>5}  {'Power':>12}  {'Rel. Power':>12}  "
      f"{'Eig idx':>14}")
for k in range(nlevels):
    rel = grouped_spectrum[k] / afp if afp > 0 else 0
    idx_range = f"[{group_indices[k, 0]}–{group_indices[k, 1]}]"
    print(f"  B{k:>4}  {grouped_spectrum[k]:>12.4f}  {rel:>12.4f}  "
          f"{idx_range:>14}")

# Whole-brain summary (physical units)
mL_in_MM3 = 1000
CM2_in_MM2 = 100
print(f"\nWhole-brain parameters:")
print(f"  Volume      = {mesh.volume / mL_in_MM3:.1f} mL")
print(f"  Surface area= {mesh.area / CM2_in_MM2:.1f} cm²")
print(f"  AFP         = {afp:.4f}")

# %%
###############################################################################
# Part 5 – Sulci and gyri spectra
###############################################################################

mean_curv_sulci = np.where(filt_mean_curv <= 0, filt_mean_curv, 0.0)
mean_curv_gyri  = np.where(filt_mean_curv > 0,  filt_mean_curv, 0.0)

gs_sulci, _, _, _ = spgy.spectrum(mean_curv_sulci, lap_b, eig_vec, eig_val)
gs_gyri,  _, _, _ = spgy.spectrum(mean_curv_gyri,  lap_b, eig_vec, eig_val)

# %%
###############################################################################
# Part 6 – Local dominance map
###############################################################################

loc_dom_band, frecomposed = spgy.local_dominance_map(
    coefficients, filt_mean_curv, nlevels, group_indices, eig_vec)

print(f"\nLocal dominance map:")
print(f"  Unique bands assigned: {np.unique(loc_dom_band.astype(int))}")
print(f"  Sulci vertices (loc_dom < 0): {(loc_dom_band < 0).sum()}")
print(f"  Gyri  vertices (loc_dom > 0): {(loc_dom_band > 0).sum()}")
print(f"  frecomposed shape: {frecomposed.shape}")

# %%
###############################################################################
# Part 7 – Visualisation
###############################################################################
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def _mdata(m, title):
    return {"vertices": m.vertices, "faces": m.faces, "title": title}


# Fig 1: filtered mean curvature on the mesh
fig1 = splt.plot_mesh(
    mesh_data=_mdata(mesh, "Filtered mean curvature"),
    intensity_data={"values": filt_mean_curv, "mode": "vertex"},
    display_settings={"colorbar_label": "Mean curvature"},
)
fig1.show()
fig1

# %%
# Fig 2: power spectrum bar chart — whole brain, sulci, gyri
band_labels = [f"B{k}" for k in range(nlevels)]

fig2 = go.Figure()
fig2.add_trace(go.Bar(
    x=band_labels, y=grouped_spectrum,
    name="Whole brain", marker_color="steelblue", opacity=0.8))
fig2.add_trace(go.Bar(
    x=band_labels, y=gs_sulci,
    name="Sulci (curv ≤ 0)", marker_color="royalblue", opacity=0.6))
fig2.add_trace(go.Bar(
    x=band_labels, y=gs_gyri,
    name="Gyri (curv > 0)", marker_color="tomato", opacity=0.6))
fig2.update_layout(
    barmode="group",
    title="SPANGY power spectrum by band",
    xaxis_title="Spectral band",
    yaxis_title="Band power",
    height=450,
)
fig2.show()
fig2

# %%
# Fig 3: local dominant band on the mesh
fig3 = splt.plot_mesh(
    mesh_data=_mdata(mesh, "Local dominant spectral band"),
    intensity_data={"values": loc_dom_band, "mode": "vertex"},
    display_settings={
        "colorbar_label": "Band (−=sulcus, +=gyrus)",
        "colorscale": "RdBu",
    },
)
fig3.show()
fig3
