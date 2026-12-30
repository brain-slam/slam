"""
.. _example_io:

=====================================
I/O: loading and saving meshes and textures
=====================================

SLAM can read and write surfaces and textures in two formats:

* **GIFTI** (``.gii``) – the standard neuroimaging surface format, supported
  by nibabel, FreeSurfer, Connectome Workbench, and others.
* **FreeSurfer binary** – the native format of FreeSurfer surface files
  (e.g. ``lh.white``, ``lh.pial``).

This example covers:

1. Loading and inspecting a GIFTI mesh.
2. Writing a mesh to GIFTI and round-tripping it back.
3. Loading and inspecting a GIFTI texture (scalar and parcellation).
4. Writing a texture to GIFTI and round-tripping it.
5. Summary statistics and simple visualisation.
"""

# Authors: Guillaume Auzias <guillaume.auzias@univ-amu.fr>
# License: MIT
# sphinx_gallery_thumbnail_number = 1

# %%
###############################################################################
# Part 1 – Load a GIFTI mesh
###############################################################################
import os
import tempfile

import numpy as np

import slam.io as sio
import slam.plot as splt

mesh_file = "../examples/data/example_mesh.gii"
mesh = sio.load_mesh(mesh_file)

n_vert = mesh.vertices.shape[0]
n_face = mesh.faces.shape[0]
print(f"Mesh loaded from: {mesh_file}")
print(f"  Vertices : {n_vert}  shape {mesh.vertices.shape}  dtype {mesh.vertices.dtype}")
print(f"  Faces    : {n_face}  shape {mesh.faces.shape}    dtype {mesh.faces.dtype}")
print(f"  Surface area : {mesh.area:.4f} mm²")
print(f"  Bounding box : min {mesh.vertices.min(axis=0)}  "
      f"max {mesh.vertices.max(axis=0)}")
print(f"  Metadata keys: {list(mesh.metadata.keys())}")

# %%
###############################################################################
# Part 2 – Write mesh to GIFTI and round-trip
###############################################################################
# Faces are stored as int32 (required by GIFTI spec); vertices as float32.
# The loaded mesh is compared vertex-by-vertex to verify correctness.

with tempfile.NamedTemporaryFile(suffix=".gii", delete=False) as f:
    tmp_mesh_path = f.name

try:
    sio.write_mesh(mesh, tmp_mesh_path)
    mesh2 = sio.load_mesh(tmp_mesh_path)
finally:
    os.unlink(tmp_mesh_path)

vert_max_err = np.abs(mesh.vertices - mesh2.vertices).max()
face_match = np.array_equal(mesh.faces, mesh2.faces)

print(f"\nMesh round-trip:")
print(f"  Max vertex error (float32): {vert_max_err:.2e} mm")
print(f"  Faces exactly preserved   : {face_match}")
print(f"  Face dtype after reload   : {mesh2.faces.dtype}")

# %%
###############################################################################
# Part 3 – Load GIFTI textures
###############################################################################
# ``load_texture`` returns a TextureND whose ``darray`` has shape
# ``(n_arrays, n_vertices)``.

texture_file = "../examples/data/example_texture.gii"
parcel_file = "../examples/data/example_texture_parcel.gii"

tex = sio.load_texture(texture_file)
parcel = sio.load_texture(parcel_file)

print(f"\nScalar texture:")
print(f"  File     : {texture_file}")
print(f"  Shape    : {tex.darray.shape}  dtype {tex.darray.dtype}")
print(f"  Range    : [{tex.darray.min():.4f}, {tex.darray.max():.4f}]")
print(f"  Mean±std : {tex.darray.mean():.4f} ± {tex.darray.std():.4f}")

print(f"\nParcellation texture:")
print(f"  File     : {parcel_file}")
print(f"  Shape    : {parcel.darray.shape}  dtype {parcel.darray.dtype}")
labels = np.unique(parcel.darray[0]).astype(int)
print(f"  Unique labels ({len(labels)}): {labels[:10]}{'...' if len(labels) > 10 else ''}")

# %%
###############################################################################
# Part 4 – Write texture to GIFTI and round-trip
###############################################################################

with tempfile.NamedTemporaryFile(suffix=".gii", delete=False) as f:
    tmp_tex_path = f.name

try:
    sio.write_texture(tex, tmp_tex_path)
    tex2 = sio.load_texture(tmp_tex_path)
finally:
    os.unlink(tmp_tex_path)

tex_max_err = np.abs(tex.darray - tex2.darray).max()
print(f"\nTexture round-trip:")
print(f"  Shape preserved   : {tex2.darray.shape == tex.darray.shape}")
print(f"  Max value error   : {tex_max_err:.2e}  (float32 precision)")

# %%
###############################################################################
# Part 5 – FileNotFoundError on missing files
###############################################################################
# All load functions raise a clear FileNotFoundError for missing paths.

for fn, path in [
    (sio.load_mesh, "/nonexistent/mesh.gii"),
    (sio.load_texture, "/nonexistent/tex.gii"),
    (sio.load_fs_mesh, "/nonexistent/lh.white"),
    (sio.load_fs_texture, "/nonexistent/lh.curv"),
]:
    try:
        fn(path)
    except FileNotFoundError as e:
        print(f"FileNotFoundError ✓  {e}")

# %%
###############################################################################
# Part 6 – Visualisation
###############################################################################

dpf = tex.darray[0]

fig1 = splt.plot_mesh(
    mesh_data={"vertices": mesh.vertices, "faces": mesh.faces,
               "title": "example_mesh.gii – DPF texture"},
    intensity_data={"values": dpf, "mode": "vertex"},
    display_settings={"colorbar_label": "DPF*"},
)
fig1.show()
fig1

# %%
# Parcellation overlay
parcel_tex = parcel.darray[0]
fig2 = splt.plot_mesh(
    mesh_data={"vertices": mesh.vertices, "faces": mesh.faces,
               "title": "example_mesh.gii – parcellation"},
    intensity_data={"values": parcel_tex, "mode": "vertex"},
    display_settings={"colorbar_label": "Parcel label"},
)
fig2.show()
fig2
