"""
.. _example_mapping:

=====================================
Surface mappings in SLAM
=====================================

SLAM provides several surface-to-surface and surface-to-plane mappings:

1. **Spherical mapping** – map a topologically-spherical mesh onto the unit
   sphere using Laplacian eigenvectors, optionally refined by conformal,
   authalic or combined energy minimisation.
2. **Disk conformal mapping** – map a disk-topology mesh onto a planar disk
   by solving a discrete harmonic map with Dirichlet boundary conditions.
3. **Möbius transformation** – fractional-linear transformation of a planar
   mesh (useful for re-centering disk mappings).
4. **Stereographic projection** – project a spherical mesh onto a plane and
   back.

For each mapping, distortion measures (angle, area, edge-length) are computed
against the original mesh.
"""

# Authors:
# Guillaume Auzias <guillaume.auzias@univ-amu.fr>
# Julien Barrès <julien.barres@etu.univ-amu.fr>

# License: MIT
# sphinx_gallery_thumbnail_number = 2

# %%
###############################################################################
# Part 1 – Imports
###############################################################################
import warnings

import numpy as np

import slam.distortion as sdst
import slam.generate_parametric_surfaces as sgps
import slam.mapping as smap
import slam.plot as splt
import slam.topology as stop

# %%
###############################################################################
# Part 2 – Disk conformal mapping of an open (disk-topology) mesh
###############################################################################

K = [-1, -1]
open_mesh = sgps.generate_quadric(K, nstep=[5, 5], random_sampling=False)
open_mesh_boundary = stop.mesh_boundary(open_mesh)

print(f"Open mesh : {open_mesh.vertices.shape[0]} vertices, "
      f"{open_mesh.faces.shape[0]} faces")
print(f"Boundary  : {len(open_mesh_boundary[0])} vertices")

disk_mesh = smap.disk_conformal_mapping(open_mesh)

# Verify boundary lies on the unit circle
bnd = open_mesh_boundary[0]
bnd_radii = np.sqrt(disk_mesh.vertices[bnd, 0] ** 2
                    + disk_mesh.vertices[bnd, 1] ** 2)
print(f"Boundary radii — min {bnd_radii.min():.4f}  "
      f"max {bnd_radii.max():.4f}  (should be ≈ 1.0)")

# %%
###############################################################################
# Part 3 – Distortion of disk mapping
###############################################################################

angle_diff = sdst.angle_difference(disk_mesh, open_mesh)
area_diff = sdst.area_difference(disk_mesh, open_mesh)
edge_diff = sdst.edge_length_difference(disk_mesh, open_mesh)

print("\nDisk conformal mapping distortion:")
print(f"  Mean |Δangle| : {np.mean(np.abs(angle_diff)):.4f}")
print(f"  Mean |Δarea|  : {np.mean(np.abs(area_diff)):.4f}")
print(f"  Mean |Δedge|  : {np.mean(np.abs(edge_diff)):.4f}")

# %%
###############################################################################
# Part 4 – Möbius transformation to re-centre the disk mapping
###############################################################################
# A Möbius transformation f(z) = (az+b)/(cz+d) can re-centre the disk
# mapping.  Here we apply a pure translation (a=1, b=offset, c=0, d=1).

centroid = complex(disk_mesh.vertices[:, 0].mean(),
                   disk_mesh.vertices[:, 1].mean())
print(f"\nDisk centroid before Möbius: ({centroid.real:.4f}, {centroid.imag:.4f})")

moebius_mesh = smap.moebius_transformation(
    1 + 0j, -centroid, 0 + 0j, 1 + 0j, disk_mesh)
centroid_after = complex(moebius_mesh.vertices[:, 0].mean(),
                         moebius_mesh.vertices[:, 1].mean())
print(f"Disk centroid after  Möbius: ({centroid_after.real:.4f}, "
      f"{centroid_after.imag:.4f})")

# %%
###############################################################################
# Part 5 – Spherical mapping with laplacian eigenvectors
###############################################################################
# Use the real cortical mesh as input — it has genus-0 (topologically spherical)
# topology, which is required by all spherical mapping methods.

import slam.io as sio
cortical_mesh = sio.load_mesh("../examples/data/example_mesh.gii")
cortical_dpf = sio.load_texture("../examples/data/example_dpf_star.gii")

print(f"\n--- Spherical mapping (example_mesh.gii) ---")
print(f"Input mesh: {cortical_mesh.vertices.shape[0]} vertices, "
      f"{cortical_mesh.faces.shape[0]} faces")

sphere_lap = smap.spherical_mapping(
    cortical_mesh, mapping_type="laplacian_eigenvectors")

radii = np.linalg.norm(sphere_lap.vertices, axis=1)
print(f"laplacian_eigenvectors: "
      f"vertex radii mean {radii.mean():.4f}  std {radii.std():.2e}")

# %%
###############################################################################
# Part 6 – Distortion of the laplacian-eigenvectors spherical mapping
###############################################################################
# The unit sphere and the cortical mesh live at different scales (radius ≈ 1
# vs. ≈ 21 mm).  Angle distortion is scale-invariant, but area and edge-length
# distortions are not.  We therefore scale the sphere to the same mean radius
# as the cortical mesh before computing distortions so all three measures are
# comparable across mapping types.

import trimesh

mean_radius = np.linalg.norm(cortical_mesh.vertices, axis=1).mean()
print(f"\nCortical mesh mean radius from origin: {mean_radius:.2f} mm")

def _scale_sphere(sph, radius):
    """Return a copy of *sph* scaled to the given radius (unit sphere → radius)."""
    return trimesh.Trimesh(
        vertices=sph.vertices * radius,
        faces=sph.faces, process=False)

sphere_lap_scaled = _scale_sphere(sphere_lap, mean_radius)

sph_angle_diff = sdst.angle_difference(sphere_lap_scaled, cortical_mesh)  # (n_faces, 3)
sph_area_diff  = sdst.area_difference(sphere_lap_scaled, cortical_mesh)   # (n_faces,)
sph_edge_diff  = sdst.edge_length_difference(sphere_lap_scaled, cortical_mesh)  # (n_edges,)

# Reduce to per-face / per-edge scalars
sph_angle_per_face = np.mean(np.abs(sph_angle_diff), axis=1)  # (n_faces,)
sph_area_per_face  = np.abs(sph_area_diff)                     # (n_faces,)

# edge_length_difference is indexed by unique edges; scatter to vertices
def _edge_to_vertex(mesh, edge_values):
    """Average per-unique-edge absolute values onto vertices."""
    out   = np.zeros(mesh.vertices.shape[0])
    count = np.zeros(mesh.vertices.shape[0])
    np.add.at(out,   mesh.edges_unique[:, 0], np.abs(edge_values))
    np.add.at(out,   mesh.edges_unique[:, 1], np.abs(edge_values))
    np.add.at(count, mesh.edges_unique[:, 0], 1)
    np.add.at(count, mesh.edges_unique[:, 1], 1)
    count[count == 0] = 1
    return out / count

def _face_to_vertex(mesh, face_values):
    """Average per-face scalar values onto vertices."""
    out   = np.zeros(mesh.vertices.shape[0])
    count = np.zeros(mesh.vertices.shape[0])
    np.add.at(out,   mesh.faces[:, 0], face_values)
    np.add.at(out,   mesh.faces[:, 1], face_values)
    np.add.at(out,   mesh.faces[:, 2], face_values)
    np.add.at(count, mesh.faces[:, 0], 1)
    np.add.at(count, mesh.faces[:, 1], 1)
    np.add.at(count, mesh.faces[:, 2], 1)
    count[count == 0] = 1
    return out / count

sph_angle_per_vert = _face_to_vertex(cortical_mesh, sph_angle_per_face)
sph_area_per_vert  = _face_to_vertex(cortical_mesh, sph_area_per_face)
sph_edge_per_vert  = _edge_to_vertex(cortical_mesh, sph_edge_diff)

print("\nSpherical mapping (laplacian eigenvectors) distortion vs cortical mesh:")
print(f"  {'Measure':<20} {'mean':>10} {'std':>10} {'max':>10}")
for name, arr in [
    ("angle (rad)",  sph_angle_per_face),
    ("area (mm²)",   sph_area_per_face),
    ("edge (mm)",    np.abs(sph_edge_diff)),
]:
    print(f"  {name:<20} {arr.mean():10.4f} {arr.std():10.4f} {arr.max():10.4f}")

# %%
###############################################################################
# Part 7 – Spherical mapping refinement (conformal, authalic, combined)
###############################################################################
# Each method is run for 100 iterations (dt=0.005) so the energy minimisation
# has enough steps to produce meaningfully different distortion profiles.
# All spheres are scaled to the cortical mesh's mean radius before comparison.

sph_results = {}
for mtype in ("conformal", "authalic", "combined"):
    sph, evol = smap.spherical_mapping(
        cortical_mesh, mapping_type=mtype, nb_it=100, dt=0.005)
    sph_s = _scale_sphere(sph, mean_radius)
    a_diff = np.mean(np.abs(sdst.angle_difference(sph_s, cortical_mesh)))
    r_diff = np.mean(np.abs(sdst.area_difference(sph_s, cortical_mesh)))
    e_diff = np.mean(np.abs(sdst.edge_length_difference(sph_s, cortical_mesh)))
    sph_results[mtype] = dict(mesh=sph, mesh_scaled=sph_s, evol=evol,
                               angle=a_diff, area=r_diff, edge=e_diff)
    print(f"{mtype:<12}:  |Δangle| {a_diff:.4f}  |Δarea| {r_diff:.4f}"
          f"  |Δedge| {e_diff:.4f}")

# %%
###############################################################################
# Part 8 – Stereographic projection round-trip
###############################################################################
# Project the southern hemisphere of the icosphere onto the plane at h=-1,
# then project it back and verify we recover the original vertices.

import trimesh

south_mask = sphere_lap.vertices[:, 2] < 0.8   # exclude near-pole vertices
south_verts = sphere_lap.vertices[south_mask]
sub = trimesh.Trimesh(vertices=south_verts,
                       faces=np.zeros((0, 3), dtype=int), process=False)

h = -1.0
plane = smap.stereo_projection(sub, h=h, invert=False)
back = smap.inverse_stereo_projection(plane, h=h, invert=False)

roundtrip_err = np.linalg.norm(back.vertices - south_verts, axis=1)
print(f"\nStereo round-trip RMSE: {roundtrip_err.mean():.2e}  "
      f"max {roundtrip_err.max():.2e}")

# %%
###############################################################################
# Part 9 – North-pole warning demonstration
###############################################################################
# Calling stereo_projection with a vertex at the north pole emits a
# RuntimeWarning (no crash).

north_pole_mesh = trimesh.Trimesh(
    vertices=np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float),
    faces=np.array([[0, 1, 2]]),
    process=False,
)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    smap.stereo_projection(north_pole_mesh, h=-1, invert=False)
print(f"\nNorth-pole warning: [{w[0].category.__name__}] {w[0].message}")

# %%
###############################################################################
# Part 10 – Visualisation
###############################################################################

def _mesh_data(m, title, opacity=1.0):
    return {"vertices": m.vertices, "faces": m.faces,
            "title": title, "opacity": opacity}


# Fig 1: original open mesh coloured by z-height
fig1 = splt.plot_mesh(
    mesh_data=_mesh_data(open_mesh, "Open mesh (Z=K1X²+K2Y²)"),
    intensity_data={"values": open_mesh.vertices[:, 2], "mode": "vertex"},
    display_settings={"colorbar_label": "Z"},
)
fig1.show()
fig1

# %%
# Fig 2: disk mapping coloured by angle distortion
fig2 = splt.plot_mesh(
    mesh_data=_mesh_data(disk_mesh, "Disk conformal mapping"),
    intensity_data={"values": np.mean(np.abs(angle_diff), axis=1),
                    "mode": "cell"},
    display_settings={"colorbar_label": "|Δangle|"},
)
fig2.show()
fig2

# %%
# Fig 3: cortical mesh and its spherical mapping side by side, both coloured
# by DPF* so the correspondence between sulci and the sphere is clear.
from plotly.subplots import make_subplots

fig3 = make_subplots(
    rows=1, cols=2,
    specs=[[{"type": "scene"}, {"type": "scene"}]],
    subplot_titles=["Cortical mesh (DPF*)", "Spherical mapping (DPF*)"],
    horizontal_spacing=0.02,
)
# splt.plot_mesh returns a Figure; extract its single Mesh3d trace
fig_cortical = splt.plot_mesh(
    mesh_data=_mesh_data(cortical_mesh, "Cortical mesh"),
    intensity_data={"values": cortical_dpf.darray[0], "mode": "vertex"},
    display_settings={"colorbar_label": "DPF*"},
)
fig_sphere = splt.plot_mesh(
    mesh_data=_mesh_data(sphere_lap, "Spherical mapping"),
    intensity_data={"values": cortical_dpf.darray[0], "mode": "vertex"},
    display_settings={"colorbar_label": "DPF*"},
)
fig3.add_trace(fig_cortical.data[0], row=1, col=1)
fig3.add_trace(fig_sphere.data[0], row=1, col=2)
fig3.update_layout(height=600)
fig3.show()
fig3

# %%
# Fig 4: angle distortion — per-face mean |Δangle|, displayed with mode "cell"
fig4 = splt.plot_mesh(
    mesh_data=_mesh_data(cortical_mesh,
                         "Spherical mapping – Angle distortion |Δangle|"),
    intensity_data={"values": sph_angle_per_face, "mode": "cell"},
    display_settings={"colorbar_label": "|Δangle| (rad)"},
)
fig4.show()
fig4

# %%
# Fig 5: area distortion — per-face |Δarea|, displayed with mode "cell"
fig5 = splt.plot_mesh(
    mesh_data=_mesh_data(cortical_mesh,
                         "Spherical mapping – Area distortion |Δarea|"),
    intensity_data={"values": sph_area_per_face, "mode": "cell"},
    display_settings={"colorbar_label": "|Δarea| (mm²)"},
)
fig5.show()
fig5

# %%
# Fig 6: edge distortion — per-vertex average of |Δedge| over incident edges
fig6 = splt.plot_mesh(
    mesh_data=_mesh_data(cortical_mesh,
                         "Spherical mapping – Edge distortion |Δedge|"),
    intensity_data={"values": sph_edge_per_vert, "mode": "vertex"},
    display_settings={"colorbar_label": "|Δedge| (mm)"},
)
fig6.show()
fig6

# %%
# Fig 7: distortion comparison bar chart across all four mapping types.
import plotly.graph_objects as go

mapping_labels = ["laplacian_eigenvectors", "conformal", "authalic", "combined"]
angle_means = [np.mean(sph_angle_per_face)] + [
    sph_results[m]["angle"] for m in ("conformal", "authalic", "combined")]
area_means  = [np.mean(sph_area_per_face)] + [
    sph_results[m]["area"]  for m in ("conformal", "authalic", "combined")]
edge_means  = [np.mean(np.abs(sph_edge_diff))] + [
    sph_results[m]["edge"]  for m in ("conformal", "authalic", "combined")]

fig7 = go.Figure(data=[
    go.Bar(name="Mean |Δangle| (rad)", x=mapping_labels, y=angle_means,
           marker_color="steelblue"),
    go.Bar(name="Mean |Δarea| (mm²)",  x=mapping_labels, y=area_means,
           marker_color="darkorange"),
    go.Bar(name="Mean |Δedge| (mm)",   x=mapping_labels, y=edge_means,
           marker_color="seagreen"),
])
fig7.update_layout(
    barmode="group",
    title="Distortion comparison across spherical mapping types",
    xaxis_title="Mapping type",
    yaxis_title="Mean absolute distortion",
    legend=dict(x=0.01, y=0.99),
    height=450,
)
fig7.show()
fig7

# %%
# Fig 8: distortion evolution during refinement iterations (conformal shown).
evol_arr = np.array(sph_results["conformal"]["evol"])
fig8 = go.Figure()
for col_idx, label in enumerate(["Angle", "Area", "Edge"]):
    fig8.add_trace(go.Scatter(
        y=evol_arr[:, col_idx],
        mode="lines+markers",
        name=f"|Δ{label}| total",
    ))
fig8.update_layout(
    title="Conformal spherical mapping – distortion evolution",
    xaxis_title="Snapshot (every 10 iterations)",
    yaxis_title="Total absolute distortion",
    height=400,
)
fig8.show()
fig8
