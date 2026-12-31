"""
Sulcal graph construction and enrichment for cortical surface analysis.

A *sulcal graph* is a compact, vertex-level representation of the cortical
folding pattern extracted by the watershed algorithm.  Each node corresponds
to one sulcal basin (characterised by its pit vertex and basin vertices), and
each edge corresponds to a ridge connecting two neighbouring basins.

Typical workflow
----------------
1. **Extract** — :func:`extract_sulcal_graph` runs the full pipeline
   (mesh features → watershed → graph construction → textures) in one call.
2. **Enrich nodes** — :func:`add_node_attribute_from_texture`,
   :func:`add_mean_value_to_nodes`.
3. **Enrich edges** — :func:`add_edge_attribute_from_texture`,
   :func:`add_edge_attribute_euclidian_distances`,
   :func:`add_edge_attribute_geodesic_distances`.
4. **Register** — :func:`vertex_index_interpolation`,
   :func:`add_coords_attribute` map graph nodes onto a template sphere.
5. **I/O** — :func:`write_graph` / :func:`load_graph` (pickle).

Node attributes (set by :func:`get_sulcal_graph`)
--------------------------------------------------
basin_label : int
    Label value from the watershed texture.
pit_index : int
    Vertex index of the basin's deepest point.
basin_vertices : array of int
    All vertex indices belonging to the basin.

Edge attributes (set by :func:`get_sulcal_graph`)
--------------------------------------------------
ridge_index : int
    Vertex index of the ridge's highest point.
ridge_vertices : array of int
    All vertex indices forming the ridge boundary.
"""

import pickle
import numpy as np
import networkx as nx
import trimesh
import slam.watershed as swat
import slam.remeshing as sre


def extract_sulcal_graph(mesh,
                         thresh_dist_perc,
                         thresh_ridge,
                         thresh_area_perc,
                         mask=None):
    """
    Extract the sulcal graph from a mesh by running
     the full watershed pipeline.

    Parameters
    ----------
    mesh : trimesh object
    thresh_dist_perc : float
        Distance threshold between pits as a percentage of the mesh's
        characteristic length.
    thresh_ridge : float
        Ridge height threshold (DPF* units); basins separated by a shallower
        ridge are merged.
    thresh_area_perc : float
        Area threshold; basins smaller than this percentage of total surface
        area are merged into their largest neighbour.
    mask : numpy array or None
        Binary exclusion mask (1 = exclude vertex). If None, all vertices
        participate in the flood.

    Returns
    -------
    graph : networkx.Graph
        Sulcal graph with node attributes inherited from basins and edge
        attributes inherited from ridges.
    atex_labels : numpy array, shape (n_vertices,)
    atex_pits : numpy array, shape (n_vertices,)
    atex_ridges : numpy array, shape (n_vertices,)
    atex_boundaries : numpy array, shape (n_vertices,)
    """
    _, dpf, voronoi = swat.compute_mesh_features(mesh)
    basins, ridges, adjacency = swat.watershed(
        mesh, voronoi, dpf,
        thresh_dist_perc, thresh_ridge, thresh_area_perc,
        mask=mask,
    )
    graph = get_sulcal_graph(adjacency, basins, ridges)
    # Fix 3: return the textures instead of discarding them
    atex_labels, atex_pits, atex_ridges, atex_boundaries = (
        get_textures_from_graph(graph, mesh))
    return graph, atex_labels, atex_pits, atex_ridges, atex_boundaries


def get_sulcal_graph(adjacency, basins, ridges):
    """
    Create a NetworkX graph from the outputs of the watershed algorithm.

    Node attributes are inherited from the basins dict; edge attributes are
    inherited from the ridges dict.  See slam/watershed.py for attribute
    details.

    Parameters
    ----------
    adjacency : (B, B) numpy array, upper-triangular
        Adjacency matrix returned by watershed(), indexed by basin position.
    basins : dict
        Basin dict returned by watershed().
    ridges : dict
        Ridge dict returned by watershed().

    Returns
    -------
    graph : networkx.Graph
    """
    graph = nx.from_numpy_array(adjacency)

    # Add node attributes
    # Fix 5 (partial): build label→position map once so edge lookup is O(1)
    node_attributes = {}
    for i, (label, values) in enumerate(basins.items()):
        node_attributes[i] = dict(basins[label])   # shallow copy
        node_attributes[i]['basin_label'] = label
    nx.set_node_attributes(graph, node_attributes)

    # Add edge attributes
    # Fix 5: use a pre-built dict for O(1) label→position lookup
    labels = list(basins.keys())
    label_to_pos = {lbl: pos for pos, lbl in enumerate(labels)}
    edge_attributes = {}
    for pair, values in ridges.items():
        i = label_to_pos[pair[0]]
        j = label_to_pos[pair[1]]
        edge_attributes[i, j] = values
    nx.set_edge_attributes(graph, edge_attributes)

    return graph


def write_graph(graph, out_graph_file):
    """
    Save a sulcal graph as a pickle file.

    Parameters
    ----------
    graph : networkx.Graph
    out_graph_file : str — path to the output file

    Returns
    -------
    int : 0 on success
    """
    with open(out_graph_file, 'wb') as f:
        pickle.dump(graph, f, pickle.HIGHEST_PROTOCOL)
    print("Graph saved in", out_graph_file)
    return 0


def load_graph(pitgraph_file):
    """
    Load a sulcal graph from a pickle file.

    Parameters
    ----------
    pitgraph_file : str — path to the pickle file

    Returns
    -------
    graph : networkx.Graph
    """
    # Fix 1: use a context manager so the file handle is always closed
    with open(pitgraph_file, 'rb') as f:
        return pickle.load(f)


def add_node_attribute_from_texture(graph, texture, attribute_name):
    """
    Add a node attribute using the texture value at each basin's pit vertex.

    Parameters
    ----------
    graph : networkx.Graph — sulcal graph with 'pit_index' node attribute
    texture : array-like, shape (n_vertices,)
    attribute_name : str

    Returns
    -------
    graph : networkx.Graph (modified in place)
    """
    node_values = {}
    for basin in graph.nodes:
        pit = graph.nodes[basin]['pit_index']
        node_values[basin] = texture[pit]
    nx.set_node_attributes(graph, values=node_values, name=attribute_name)
    return graph


def add_edge_attribute_from_texture(graph, texture, attribute_name):
    """
    Add an edge attribute using the texture value at each ridge vertex.

    Parameters
    ----------
    graph : networkx.Graph — sulcal graph with 'ridge_index' edge attribute
    texture : array-like, shape (n_vertices,)
    attribute_name : str

    Returns
    -------
    graph : networkx.Graph (modified in place)
    """
    # Fix 2: iterate over graph.edges directly instead of building a dense
    # (B×B) adjacency matrix where missing edges default to vertex index 0.
    ridge_dict = {}
    for i, j in graph.edges:
        ridge_idx = graph.edges[(i, j)]['ridge_index']
        ridge_dict[(i, j)] = float(texture[ridge_idx])
    nx.set_edge_attributes(graph, ridge_dict, name=attribute_name)
    return graph


def add_edge_attribute_euclidian_distances(graph, mesh):
    """
    Add Euclidean distance attributes between pits and ridges to each edge.

    Attributes added per edge
    -------------------------
    euclidian_distance_btw_ridge_pit_i : float
    euclidian_distance_btw_ridge_pit_j : float
    euclidian_distance_btw_pits        : float
    euclidian_distance_btw_pits_via_ridge : float

    Parameters
    ----------
    graph : networkx.Graph — sulcal graph
    mesh : trimesh object

    Returns
    -------
    graph : networkx.Graph (modified in place)
    """
    eudistances = {}
    for i, j in graph.edges:
        # Fix 6: use np.linalg.norm instead of np.sqrt(np.sum(np.power(...)))
        coords_ridge = mesh.vertices[graph.edges[(i, j)]['ridge_index'], :]
        coords_i = mesh.vertices[graph.nodes[i]['pit_index'], :]
        coords_j = mesh.vertices[graph.nodes[j]['pit_index'], :]
        dist_i_r = float(np.linalg.norm(coords_ridge - coords_i))
        dist_j_r = float(np.linalg.norm(coords_ridge - coords_j))
        dist_i_j = float(np.linalg.norm(coords_i - coords_j))
        eudistances[(i, j)] = {
            'euclidian_distance_btw_ridge_pit_i': dist_i_r,
            'euclidian_distance_btw_ridge_pit_j': dist_j_r,
            'euclidian_distance_btw_pits': dist_i_j,
            'euclidian_distance_btw_pits_via_ridge': dist_i_r + dist_j_r,
        }
    nx.set_edge_attributes(graph, eudistances)
    return graph


##################################################################
#   old versions of geodesic distances computations based on
#   gdist that is 20x slower than potpourri3d
# def add_edge_attribute_geodesic_distances_btw_pits(graph, mesh):
# def add_edge_attribute_geodesic_distances_to_ridge(graph, mesh):
# (removed — superseded by add_edge_attribute_geodesic_distances)


def add_edge_attribute_geodesic_distances(graph, mesh):
    """
    Add geodesic distance attributes between ridge and pits to each edge.

    Uses potpourri3d's heat-method solver. The solver is initialised once
    and distances are computed once per *unique ridge vertex* (not once per
    edge), eliminating redundant solves when multiple edges share a ridge.

    Attributes added per edge
    -------------------------
    geodesic_distance_btw_ridge_pit_i : float
    geodesic_distance_btw_ridge_pit_j : float
    geodesic_distance_btw_pits        : float (sum of above)

    Parameters
    ----------
    graph : networkx.Graph — sulcal graph with 'ridge_index' edge attribute
    mesh : trimesh object

    Returns
    -------
    graph : networkx.Graph (modified in place)
    """
    import potpourri3d as pp3d
    solver = pp3d.MeshHeatMethodDistanceSolver(mesh.vertices, mesh.faces)

    # Fix 7: compute geodesic distances once per unique ridge vertex
    unique_ridges = {graph.edges[(i, j)]['ridge_index']
                     for i, j in graph.edges}
    distances_from_ridge = {
        ridge: solver.compute_distance(int(ridge))
        for ridge in unique_ridges
    }

    geodistances = {}
    for i, j in graph.edges:
        ridge = graph.edges[(i, j)]['ridge_index']
        pit_i = graph.nodes[i]['pit_index']
        pit_j = graph.nodes[j]['pit_index']
        v_pp = distances_from_ridge[ridge]
        d_i = float(v_pp[int(pit_i)])
        d_j = float(v_pp[int(pit_j)])
        geodistances[(i, j)] = {
            'geodesic_distance_btw_ridge_pit_i': d_i,
            'geodesic_distance_btw_ridge_pit_j': d_j,
            'geodesic_distance_btw_pits': d_i + d_j,
        }
    nx.set_edge_attributes(graph, geodistances)
    return graph


def add_mean_value_to_nodes(graph, texture, attribute_name):
    """
    Add the mean texture value over each basin's vertices as a node attribute.

    Parameters
    ----------
    graph : networkx.Graph — sulcal graph with 'basin_vertices' node attribute
    texture : array-like, shape (n_vertices,)
    attribute_name : str

    Returns
    -------
    graph : networkx.Graph (modified in place)
    """
    average_values = {}
    for basin in graph.nodes:
        vertices = graph.nodes[basin]['basin_vertices']
        average_values[basin] = float(np.mean(texture[vertices]))
    nx.set_node_attributes(graph, average_values, name=attribute_name)
    return graph


def get_textures_from_graph(graph, mesh):
    """
    Build per-vertex texture arrays from a sulcal graph.

    Parameters
    ----------
    graph : networkx.Graph — sulcal graph
    mesh : trimesh object

    Returns
    -------
    atex_labels : (n_vertices,) int64 — basin label; −1
    for unlabelled vertices
    atex_pits : (n_vertices,) float64 — 1 at pit vertices,
     0 elsewhere
    atex_ridges : (n_vertices,) float64 — 1 at ridge_index
     vertices, 0 elsewhere
    atex_boundaries : (n_vertices,) float64 — 1 at basin
     boundary vertices, 0 elsewhere
    """
    n = len(mesh.vertices)

    atex_labels = np.full(n, -1, dtype=np.int64)
    for b in graph.nodes:
        atex_labels[graph.nodes[b]['basin_vertices']] = (
            graph.nodes[b]['basin_label'])

    atex_pits = np.zeros(n)
    pits_indices = list(nx.get_node_attributes(graph, 'pit_index').values())
    atex_pits[pits_indices] = 1

    atex_ridges = np.zeros(n)
    ridges_indices = list(
        nx.get_edge_attributes(graph, 'ridge_index').values())
    atex_ridges[ridges_indices] = 1

    atex_boundaries = np.zeros(n)
    for bound in nx.get_edge_attributes(graph, 'ridge_vertices').values():
        atex_boundaries[bound] = 1

    return atex_labels, atex_pits, atex_ridges, atex_boundaries


def vertex_index_interpolation(graph, target_spherical_mesh,
                               graph_spherical_coords_attribute,
                               interpolated_attribute='interp_vertex_index'):
    """
    Nearest-neighbour interpolation of node spherical coordinates onto a
    template spherical mesh.

    Parameters
    ----------
    graph : networkx.Graph
    target_spherical_mesh : trimesh object — template sphere
    graph_spherical_coords_attribute : str — node attribute name for 3-D
        spherical coordinates
    interpolated_attribute : str — name for the new node attribute

    Returns
    -------
    graph : networkx.Graph (modified in place)
    """
    nodes_spherical_3D_coords = np.array(
        list(nx.get_node_attributes(
            graph, graph_spherical_coords_attribute).values()))

    # Fix 4: use faces=np.empty((0, 3), dtype=int) instead of faces=None
    # to avoid trimesh warnings/errors on newer versions.
    source_mesh = trimesh.Trimesh(
        vertices=nodes_spherical_3D_coords,
        faces=np.empty((0, 3), dtype=int),
        process=False,
    )

    target_vertex_index = sre.spherical_interpolation_nearest_neighbor(
        target_spherical_mesh, source_mesh, normalize_spheres=False)
    node_att = {}
    for node, interp_ind in zip(graph.nodes, target_vertex_index):
        node_att[node] = int(interp_ind)
    nx.set_node_attributes(graph, values=node_att, name=interpolated_attribute)
    return graph


def add_coords_attribute(graph, mesh, attribute_vert_index, new_attribute_key):
    """
    Add 3-D vertex coordinates as a node attribute, looked up by an existing
    per-node vertex-index attribute.

    Parameters
    ----------
    graph : networkx.Graph
    mesh : trimesh object
    attribute_vert_index : str — node attribute containing the vertex index
    new_attribute_key : str — name for the new coordinate attribute

    Returns
    -------
    graph : networkx.Graph (modified in place)
    """
    nodes_vert_index = np.array(
        list(nx.get_node_attributes(graph, attribute_vert_index).values()))
    attribute_array = mesh.vertices[nodes_vert_index, :]
    node_att = {node: coords
                for node, coords in zip(graph.nodes, attribute_array)}
    nx.set_node_attributes(graph, values=node_att, name=new_attribute_key)
    return graph
