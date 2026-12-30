"""
.. _example_sulcal_depth:

=====================================
Sulcal depth: DPF and DPF*
=====================================

This example demonstrates two sulcal depth estimators implemented in SLAM:

1. **DPF** – Depth Potential Function (Boucher et al., 2009)
   solves a regularised Laplacian system weighted by mean curvature.

2. **DPF*** – scale-invariant DPF (Dieudonné, Auzias & Lefèvre, 2026)
   normalises the mesh by a characteristic length before solving, making
   the result independent of brain size.

Reference
---------
Boucher, M., Whitesides, S., & Evans, A. (2009).
Depth potential function for folding pattern representation, registration
and analysis.
*Medical Image Analysis*, 13(2), 203–214.
https://doi.org/10.1016/j.media.2008.09.001

Maxime Dieudonné et al., “Scale-Invariant Brain Morphometry: Application
to Sulcal Depth,” *Computers in Biology and Medicine*
212 (August 2026): 111754,
https://doi.org/10.1016/j.compbiomed.2026.111754.
https://arxiv.org/abs/2501.05436
"""

# Authors: Guillaume Auzias <guillaume.auzias@univ-amu.fr>
# License: MIT
# sphinx_gallery_thumbnail_number = 2

# %%
###############################################################################
# Part 1 – Imports and mesh loading
###############################################################################
import numpy as np

import slam.io as sio
import slam.plot as splt
import slam.sulcal_depth as sdepth

mesh = sio.load_mesh("../examples/data/example_mesh.gii")
n_vert = mesh.vertices.shape[0]
print(f"Mesh: {n_vert} vertices, {mesh.faces.shape[0]} faces")
print(f"Volume (mesh)      : {mesh.volume:.2f} mm³")
print(f"Volume (hull)      : {mesh.convex_hull.volume:.2f} mm³")
print(f"Surface area       : {mesh.area:.2f} mm²")

# %%
###############################################################################
# Part 2 – DPF (Boucher 2009)
###############################################################################
# The regularisation parameter alpha controls the spatial scale of interest:
# small alpha → global depth, large alpha → local depth.

alphas_dpf = [0.03, 0.1, 0.3]
dpf_list = sdepth.depth_potential_function(mesh, alphas=alphas_dpf)

print(f"\nDPF (alpha sweep {alphas_dpf}):")
for alpha, dpf in zip(alphas_dpf, dpf_list):
    print(f"  alpha={alpha:.2f}  "
          f"range [{dpf.min():.4f}, {dpf.max():.4f}]  "
          f"mean {dpf.mean():.4f}  std {dpf.std():.4f}")

# %%
###############################################################################
# Part 3 – DPF* (Dieudonné 2026) with all adaptation modes
###############################################################################

print("\nDPF* (adaptation comparison):")
print(f"  {'Adaptation':<15} {'lc (mm)':>10} {'range':>24} {'std':>8}")
dpf_star_results = {}
for mode in ('volume_hull', 'volume', 'surface'):
    dpf_list_s, lc = sdepth.dpf_star(mesh, adaptation=mode)
    d = dpf_list_s[0]
    dpf_star_results[mode] = (d, lc)
    print(f"  {mode:<15} {lc:>10.3f}  "
          f"[{d.min():.4f}, {d.max():.4f}]  {d.std():>8.4f}")

# Default mode (volume_hull)
dpf_star, lc = dpf_star_results['volume_hull']
abs_dpf_star = lc * dpf_star

print(f"\nDPF* (volume_hull, default alpha=500):")
print(f"  Characteristic length lc = {lc:.3f} mm")
print(f"  Normalised DPF* : mean {dpf_star.mean():.4f}  std {dpf_star.std():.4f}")
print(f"  Absolute DPF*   : mean {abs_dpf_star.mean():.4f} mm  "
      f"std {abs_dpf_star.std():.4f} mm")

# %%
###############################################################################
# Part 4 – Comparison: DPF vs DPF* (correlation)
###############################################################################

dpf_ref = dpf_list[0]   # DPF with alpha=0.03
corr = float(np.corrcoef(dpf_ref, dpf_star)[0, 1])
print(f"\nCorrelation DPF (α=0.03) vs DPF* (volume_hull): {corr:.4f}")

# %%
###############################################################################
# Part 5 – Visualisation
###############################################################################

def _mdata(m, title):
    return {"vertices": m.vertices, "faces": m.faces, "title": title}


# Fig 1: DPF (alpha=0.03)
fig1 = splt.plot_mesh(
    mesh_data=_mdata(mesh, f"DPF (α={alphas_dpf[0]})"),
    intensity_data={"values": dpf_ref, "mode": "vertex"},
    display_settings={"colorbar_label": "DPF"},
)
fig1.show()
fig1

# %%
# Fig 2: DPF* (normalised, volume_hull)
fig2 = splt.plot_mesh(
    mesh_data=_mdata(mesh, "DPF* (normalised, volume_hull)"),
    intensity_data={"values": dpf_star, "mode": "vertex"},
    display_settings={"colorbar_label": "DPF*"},
)
fig2.show()
fig2

# %%
# Fig 3: absolute DPF* (in mm)
fig3 = splt.plot_mesh(
    mesh_data=_mdata(mesh, f"Absolute DPF* = lc × DPF*  (lc={lc:.1f} mm)"),
    intensity_data={"values": abs_dpf_star, "mode": "vertex"},
    display_settings={"colorbar_label": "Absolute DPF* (mm)"},
)
fig3.show()
fig3
