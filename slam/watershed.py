"""
Watershed-by-flooding algorithm for sulcal segmentation on cortical meshes.

The algorithm segments the cortical surface into sulcal *basins* separated by
*ridges*, following the watershed-by-flooding approach of Auzias et al. (2015).
Deepest points (sulcal pits) are found first; the flood propagates upward,
merging neighbouring basins when the ridge between them is too shallow or the
pits are too close together.

Reference
---------
Auzias, G., Brun, L., Deruelle, C., & Coulon, O. (2015).
*Deep sulcal landmarks: algorithmic and conceptual improvements in the
definition and extraction of sulcal pits.* NeuroImage, 111, 12–25.

Main entry points
-----------------
compute_mesh_features(mesh)
    Compute mean curvature, DPF★ and Voronoi vertex areas from a mesh.
    These are the three inputs required by :func:`watershed`.

watershed(mesh, voronoi, dpf_star, thresh_dist_perc, thresh_ridge,
          thresh_area_perc, mask=None)
    Run the full watershed-by-flooding pipeline and return basin / ridge
    dictionaries and an adjacency matrix.

Texture extraction helpers
--------------------------
get_textures_from_dict(mesh, basins, ridges)
    Per-vertex label, pit and ridge textures.
get_texture_boundaries_from_dict(mesh, ridges)
    Per-vertex ridge-boundary texture.

Attribute accessors
-------------------
get_basins_attribute(basins, attribute)
    Collect a single attribute across all basins as a list.
get_ridges_attribute(ridges, attribute)
    Collect a single attribute across all ridges as a list.

Output data structures
----------------------
basins : dict  {label: {…}}
    ``pit_index``      – vertex index of the sulcal pit
    ``pit_depth``      – DPF★ value at the pit
    ``basin_vertices`` – list of all vertex indices in the basin
    ``basin_area``     – total Voronoi area of the basin (mm²)

ridges : dict  {(label_i, label_j): {…}}
    ``ridge_index``      – vertex index of the highest ridge point
    ``ridge_depth``      – DPF★ value at the ridge point
    ``ridge_height_min`` – depth difference to the shallowest pit
    ``ridge_height_max`` – depth difference to the deepest pit
    ``ridge_length``     – number of vertices on the boundary
    ``ridge_vertices``   – array of boundary vertex indices

adjacency : (n_basins, n_basins) int64 ndarray
    Upper-triangular adjacency matrix; ``adjacency[i, j] == 1`` when
    basin *i* and basin *j* share a ridge.
"""

import heapq
import numpy as np
from slam import (curvature, vertex_voronoi,
                  sulcal_depth, utils)
import potpourri3d as pp3d


def compute_mesh_features(mesh):
    """
    Function that computes the mean curvature, the depth potential function
    and the voronoi areas of a mesh.
    Returns numpy arrays.
    Parameters
    ----------
    mesh

    Returns
    -------

    """
    # Compute vertex mean curvature
    print("\n\tComputing the curvature\n")
    PrincipalCurvatures, _, _ = curvature.curvatures_and_derivatives(mesh)
    mean_curv = (
            0.5 * (PrincipalCurvatures[0, :] + PrincipalCurvatures[1, :]))
    filt_mean_curv = \
        (utils.z_score_filtering(np.array([mean_curv]), z_thresh=3))
    mean_curvature = filt_mean_curv[0]

    # Compute vertex depth potential function
    print("\n\tComputing the DPF*\n")
    # returns a list of dpf for different alpha values
    dpf, lc = sulcal_depth.dpf_star(mesh,
                                    alphas=[500],
                                    curvature=mean_curvature)
    dpf = dpf[0]

    # Compute vertex voronoi areas
    print("\n\tComputing Voronoi's vertex\n")
    voronoi = vertex_voronoi.vertex_voronoi(mesh)

    return mean_curvature, dpf, voronoi


# def normalize_thresholds(voronoi,
#                          thresh_dist=20.0,
#                          thresh_ridge=1.5,
#                          thresh_area=50.0,
#                          side="left"):
#     """
#     Function that normalizes the thresholds for the watershed algorithm.
#     Threshold on basin's area is normalized by the surface area of the mesh.
#     Threshold on distance between pits is normalized by the square root of
#     the surface area.
#
#     :args: voronoi(numpy array): voronoi areas of the mesh
#     :args: thresh_dist(float): distance threshold for the watershed algorithm
#     :args: thresh_ridge(float): ridge threshold for the watershed algorithm
#     :args: thresh_area(float): area threshold for the watershed algorithm
#     :args: side: side of the brain (left or right)
#     :return: normalized thresholds (thresh_dist, thresh_ridge, thresh_area)
#
#     Parameters
#     ----------
#     voronoi
#     thresh_dist
#     thresh_ridge
#     thresh_area
#     side
#
#     Returns
#     -------
#     Normalized watershed parameters
#     """
#
#     # normalization
#     print("\n\tComputing the surface area\n")
#     mesh_area = np.sum(voronoi)
#     mesh_area_sqrt = np.sqrt(mesh_area)
#
#     # Set group average values
#     # from OASIS database
#     # group_average_fiedler_length = 238.25 if side == "right" else 235.95
#     # group_average_surface_area = 91433.68 if side == "right" else 91369.33
#     # from HCP database
#     group_average_surface_area = 92161.30 if side == "right" else 91530.63
#     group_average_surface_area_sqrt = 303.20 if side == "right" else 302.16
#
#     # Normalize the thresholds regarding brain size
#     thresh_dist *= mesh_area_sqrt / group_average_surface_area_sqrt
#     thresh_area *= mesh_area / group_average_surface_area
#
#     # Stay at input precision level
#     thresh_dist = round(thresh_dist, 1)
#     thresh_area = round(thresh_area, 1)
#
#     return thresh_dist, thresh_ridge, thresh_area


def watershed(mesh, voronoi, dpf_star, thresh_dist_perc, thresh_ridge,
              thresh_area_perc, mask=None):
    """
    Sulcal segmentation and sulcal pits extraction using watershed by
    flooding.

    Reference paper is:
    G. Auzias, L.Brun, C. Deruelle, O. Coulon. 2015. Deep sulcal
    landmarks: algorithmic and conceptual improvements in the definition
     and extraction of sulcal pits. NeuroImage

    A related approach can be found in:
    Rettmann ME, Han X, Xu C, Prince JL. 2002. Automated
    sulcal segmentation using watersheds on the cortical
    surface. Neuroimage. 15:329-344.

    Parameters
    ----------
    mesh : white matter triangular mesh of subject (trimesh object)
    voronoi : voronoi area for each vertex (numpy array)
    dpf_star : depth measure for each vertex. Deepest points should have
     smaller values (numpy array)
    thresh_dist_perc : threshold on the distance between pits as a
        percentage of the characteristic length of the input mesh
    thresh_ridge : threshold on the ridge height
    thresh_area_perc : threshold on the basin area as a percentage of
        the surface area of the input mesh
    mask : binary array for cingular pole exclusion (with ones in the
    region to exclude)

    Returns
    -------
    basins : dictionary with basin properties
        basins[label] = {}
            'pit_index': vertex index of the sulcal pit
            'pit_depth': depth of the sulcal pit
            'basin_vertices': list of vertices in the basin
            'basin_area': area of the basin
    ridges : dict with properties of the ridge between basin i and basin j
        ridges[(i,j)] = {}
            'ridge_index': vertex index of the ridge point
            'ridge_depth': depth of the ridge point
            'ridge_height_min': depth difference between ridge point and
            shallowest pit
            'ridge_height_max': depth difference between ridge point and
            deepest pit
            'ridge_length': number of vertices along the frontier
            between basins
    adjacency : upper-triangular adjacency matrix of the basins
        adjacency[i,j] = 1 if basin i and j are adjacent (i < j), 0 otherwise
    """

    # Fix 5: validate input array sizes early to give clear error messages
    n_vertices = mesh.vertices.shape[0]
    assert dpf_star.size == n_vertices, (
        f"dpf_star has {dpf_star.size} elements but mesh has "
        f"{n_vertices} vertices")
    assert voronoi.size == n_vertices, (
        f"voronoi has {voronoi.size} elements but mesh has "
        f"{n_vertices} vertices")

    # ====================================================================
    # NORMALIZE THE THRESHOLD VALUE FOR DISTANCE WRT CHARACTERISTIC LENGTH
    # compute the 1D characteristic length
    # as the cubic root of the volume of the convex hull of the input mesh
    hull = mesh.convex_hull
    vol_hull = hull.volume
    charac_length = np.power(vol_hull, 1/3)
    thresh_dist = thresh_dist_perc * charac_length / 100
    # =====================================================================
    # NORMALIZE THE THRESHOLD VALUE FOR AREA WRT THE AREA OF THE INPUT MESH
    thresh_area = thresh_area_perc * mesh.area / 100

    print('Computing watershed by flooding...')
    print('Thresholds provided:')
    print('-Distance between 2 pits:',
          thresh_dist_perc, '% <=>', thresh_dist, 'mm')
    print('-Ridge height:', thresh_ridge)
    print('-Basin area:', thresh_area_perc, '% <=>', thresh_area, 'mm2')

    # Initialize output tables and dictionaries
    vert_idx = np.arange(n_vertices)  # vertex index
    vert_depth = dpf_star.reshape(n_vertices)
    vert_area = voronoi.reshape(n_vertices)
    # vertex labels (initialized to -1)
    vert_label = np.full(n_vertices, -1, dtype=np.int64)
    vert_neigh = mesh.vertex_neighbors  # list of lists of neighbors
    basins = {}
    # Use a dict-of-sets for adjacency during the flood to avoid allocating an
    # (n_vertices x n_vertices) dense array, which is infeasible for large
    # cortical meshes (e.g. ~144 GiB for 139k vertices).
    # adj_set[i] is the set of basin labels adjacent to basin i.
    # At the end, the dict is converted to a small dense matrix of size
    # (n_basins x n_basins), which is the shape callers expect.
    adj_set = {}   # label -> set of adjacent labels

    # Apply exclusion mask
    # All nodes included in the exclusion mask are not taken into
    # account in the watershed process. Masked vertices are never labelled
    # and remain at -1 in vert_label; get_textures_from_dict will return
    # atex_labels = -1 for them, which is intentional.
    if mask is None:
        mask = np.zeros(dpf_star.shape)
    mask_indices = np.where(mask == 1)[0]
    nodes = np.vstack((vert_idx, vert_depth)).T
    nodes = np.delete(nodes, mask_indices, axis=0)

    # if thresh_dist_perc < 100%, then we will need to compute
    # geodesic distances, so we initialize the solver that will
    # be used below
    if thresh_dist_perc < 100:
        solver = pp3d.MeshHeatMethodDistanceSolver(mesh.vertices, mesh.faces)

    # Sorting step
    # All nodes of the mesh are sorted by their depth
    # (deepest nodes = smallest values first)
    nodes_sorted_by_depth = nodes[nodes[:, 1].argsort()]
    idx = int(nodes_sorted_by_depth[0, 0])
    # Initialize of the first basin with first pit: deepest node
    # the label (and thus the key) of this basin is 0
    new_label = 0
    vert_label[idx] = new_label
    basins[new_label] = {}
    basins[new_label]['pit_index'] = idx
    basins[new_label]['basin_vertices'] = [idx]
    # print("new basin label: ", new_label)

    for node in nodes_sorted_by_depth[1:]:

        idx = int(node[0])
        # indices of neighbors
        neigh_idx = np.array(vert_neigh[idx]).astype(int)
        # labels of neighbors
        neigh_labels = vert_label[neigh_idx]
        # Keep only labelled neighbors
        neigh_idx = neigh_idx[:, None][neigh_labels != -1]
        neigh_labels = neigh_labels[neigh_labels != -1]
        NL = np.unique(neigh_labels)

        #############################################################
        # Case 1: all of its neighbors are unlabeled. Then, this node
        # corresponds to the deepest point of a new catchment basin.
        #############################################################
        if len(NL) == 0:
            new_label += 1  # max(basins.keys()) + 1
            # print("new basin label: ", new_label)
            # Update vertex
            vert_label[idx] = new_label
            # Update basins
            basins[new_label] = {}
            basins[new_label]['pit_index'] = idx
            basins[new_label]['basin_vertices'] = [idx]
            adj_set[new_label] = set()

        #############################################################
        # Case 2: the node is the neighbor of only one catchment basin.
        # Then, this node is assigned to the corresponding basin.
        #############################################################
        elif len(NL) == 1:
            # Update vertex
            vert_label[idx] = NL[0]
            # Update basin
            basins[NL[0]]['basin_vertices'].append(idx)

        ##############################################################
        # Case 3: the node is the neighbor of two or more catchment basins.
        # Then, this node is a ridge point where each pair of basins join.
        # It is assigned to the basin represented by the deepest neighbor
        # vertex, or the lowest label if same depth.
        # Then the conditions for merging two basins are tested (distance
        # between the two pits and ridge height).
        ################################################################
        else:
            # Fix 2: find the minimum depth among neighbours and pick the
            # lowest label among all neighbours sharing that minimum depth,
            # enforcing the documented tiebreak rule.
            # neigh_idx may be a 2-D column vector after the [:, None] filter
            # above; flatten it before indexing vert_depth so the mask is 1-D.
            neigh_idx_flat = neigh_idx.ravel()
            min_depth_val = np.min(vert_depth[neigh_idx_flat])
            min_depth_mask = vert_depth[neigh_idx_flat] == min_depth_val
            lab = int(np.min(neigh_labels[min_depth_mask]))
            # Update vertex
            vert_label[idx] = lab
            # Update basin
            basins[lab]['basin_vertices'].append(idx)

            # MERGING between pairs of neighbor catchment basins
            # The merging condition is questioned between the intersection
            # label (lab) and all other neighbors.
            # The merging condition is only questioned if the basins
            # have never met yet (no existing ridge point)

            # NL.sort()  # NL is already sorted when using np.unique()
            NL = np.delete(NL, NL == lab)
            for neighbor_lab in NL:
                # Fix 6: replace O(V log V) np.unique(vert_label) membership
                # test with O(1) dict lookup.
                if neighbor_lab in basins and lab in basins:
                    # Forcing label_i < label_j so that
                    # pit(i) is always deeper than pit(j)
                    label_i = min(lab, neighbor_lab)
                    label_j = max(lab, neighbor_lab)
                    if label_j not in adj_set.get(label_i, set()):

                        merging = 0

                        # Compute ridge height
                        ridge_height = (
                            abs(vert_depth[basins[label_j]['pit_index']]
                                - node[1]))

                        # # debug: ensure that
                        # # ridge_height_label_i < ridge_height_label_j
                        # ridge_height_cus = (
                        #     abs(vert_depth[basins[label_i]['pit_index']]
                        #         - node[1]))
                        # print("ridge_height=", ridge_height)
                        # print("ridge_height_cus=", ridge_height_cus)
                        # print("ridge_height<ridge_height_cus :: ",
                        # ridge_height < ridge_height_cus)
                        # print(ridge_height, thresh_ridge)
                        if ridge_height < thresh_ridge:
                            if thresh_dist_perc < 100:
                                # print("compute gdist")
                                # Compute distance between pits
                                v_pp = solver.compute_distance(
                                    int(basins[label_i]['pit_index']))
                                v = float(
                                    v_pp[int(basins[label_j]['pit_index'])])
                                # from slam import geodesics
                                # v_old = geodesics.compute_gdist(
                                #     mesh,
                                #     basins[label_i]['pit_index'],
                                #     basins[label_j]['pit_index'])
                                # print(v_old, v, abs(v_old-v)/v_old)
                            else:
                                v = 0
                            if v < thresh_dist:
                                # print('merging of',label_j,'into',label_i)
                                merging = 1
                                # Update vertex
                                vert_label[
                                    np.where(vert_label == label_j)[0]]\
                                    = label_i
                                # Update basin
                                basins[label_i]['basin_vertices'].extend(
                                    basins[label_j]['basin_vertices'])
                                del basins[label_j]
                                # Update adjacency: merge j's neighbours into i
                                neighbours_j = adj_set.pop(label_j, set())
                                neighbours_j.discard(label_i)
                                adj_set[label_i] = (
                                    adj_set.get(label_i, set()) | neighbours_j)
                                # Update reverse edges: replace label_j with
                                # label_i in every neighbour's adjacency set
                                for nb in neighbours_j:
                                    s = adj_set.get(nb, set())
                                    s.discard(label_j)
                                    s.add(label_i)
                                    adj_set[nb] = s

                                if label_j == lab:
                                    # lab disappears and is replaced by the
                                    # parent label which becomes adjacent
                                    # to other neighbors.
                                    # Continue the loop to test merge
                                    # with this new lab.
                                    lab = neighbor_lab

                        # Create a new entry in the ridge dictionary
                        if not merging:
                            adj_set.setdefault(label_i, set()).add(label_j)
                            adj_set.setdefault(label_j, set()).add(label_i)

    # print('Number of basins before filtering on basin area:', len(basins))
    #################################################################
    # FILTERING OF SMALL BASINS
    # Last merging step on area criterion after the watershed process
    # Each basin which area is less than thresh_area is merged into the
    # neighbor basin it shares the largest border with.
    ##################################################################
    # Select basins with area < thresh_area
    for label in basins:
        basins[label]['pit_depth'] = vert_depth[basins[label]['pit_index']]
        basins[label]['basin_area'] = (
            np.sum(vert_area[basins[label]['basin_vertices']]))

    # Fix 1: replace the index-based while loop (which skips entries after
    # deletion) with a min-heap. Each pop gives the smallest-area basin still
    # needing processing; stale entries (already merged) are skipped by the
    # `basin not in basins` guard.
    # Fix 4: use np.empty((0, 2)) so basins2merge is always 2-D.
    small_basins = [
        (basins[label]['basin_area'], label)
        for label in basins
        if basins[label]['basin_area'] <= thresh_area
    ]
    heapq.heapify(small_basins)

    while small_basins:
        area, basin = heapq.heappop(small_basins)
        # Skip if already merged or grown past the threshold
        if basin not in basins:
            continue
        if basins[basin]['basin_area'] > thresh_area:
            continue

        # Find neighboring basins
        neigh_basins = np.array(
            [nb for nb in adj_set.get(basin, set()) if nb != basin],
            dtype=np.int64)

        if len(neigh_basins) == 0:
            continue

        # Find parent_basin as the one sharing the largest border
        # so the higher ridges_length
        # Fix 8: vectorise ridge-boundary computation with boolean indexing
        # on vert_label instead of a nested Python loop.
        ridges_length = []
        for n_b in neigh_basins:
            basin_verts = np.array(basins[basin]['basin_vertices'])
            all_neigh = np.concatenate(
                [np.array(vert_neigh[bv]) for bv in basin_verts])
            ridge_verts = all_neigh[vert_label[all_neigh] == n_b]
            ridges_length.append(len(np.unique(ridge_verts)))
        parent_basin = int(neigh_basins[np.argmax(ridges_length)])

        # Update vertex label, that is used to find neighbouring basins
        vert_label[np.where(vert_label == basin)[0]] = parent_basin
        # Update basin
        basins[parent_basin]['basin_vertices'].extend(
            basins[basin]['basin_vertices'])
        basins[parent_basin]['basin_area'] += basins[basin]['basin_area']
        del basins[basin]
        # Update adjacency: merge basin's neighbours into parent_basin
        neighbours_basin = adj_set.pop(basin, set())
        neighbours_basin.discard(parent_basin)
        adj_set[parent_basin] = (
            adj_set.get(parent_basin, set()) | neighbours_basin)
        for nb in neighbours_basin:
            s = adj_set.get(nb, set())
            s.discard(basin)
            s.add(parent_basin)
            adj_set[nb] = s

        # If parent_basin is now small enough to need merging itself,
        # push it onto the heap so it gets processed.
        if basins[parent_basin]['basin_area'] <= thresh_area:
            heapq.heappush(
                small_basins,
                (basins[parent_basin]['basin_area'], parent_basin))

    # print('Number of basins after filtering:', len(basins))
    # Convert adj_set to a compact dense upper-triangular matrix indexed by
    # position in basins_labels (not by raw label), so callers get the same
    # (n_basins x n_basins) shape as before.
    basins_labels = list(basins.keys())
    label_to_pos = {lbl: pos for pos, lbl in enumerate(basins_labels)}
    n_basins = len(basins_labels)
    adjacency_triu = np.zeros((n_basins, n_basins), dtype=np.int64)
    for lbl_i, neighbours in adj_set.items():
        if lbl_i not in label_to_pos:
            continue
        pos_i = label_to_pos[lbl_i]
        for lbl_j in neighbours:
            if lbl_j not in label_to_pos:
                continue
            pos_j = label_to_pos[lbl_j]
            if pos_i < pos_j:
                adjacency_triu[pos_i, pos_j] = 1

    # Create a dictionary with ridge properties
    ridges = {}
    adjacency_index = np.array(np.where(adjacency_triu != 0)).T
    # Remap position indices back to basin labels for the ridge dict keys
    pos_to_label = {pos: lbl for pos, lbl in enumerate(basins_labels)}
    # Build the pit set once here; it is the same for every ridge pair.
    pit_set = {b['pit_index'] for b in basins.values()}
    degenerate_pairs = []  # (i, j) where all ridge vertices are pits
    for pos_i, pos_j in adjacency_index:
        # Map position indices back to actual basin labels
        i = pos_to_label[pos_i]
        j = pos_to_label[pos_j]
        # ridge_vertices correspond to the indices of the vertices
        # located on the boundary between the two basins
        # Fix 3 + Fix 8: use a distinct loop variable (basin_v) to avoid
        # shadowing, and vectorise the inner lookup with boolean indexing.
        basin_verts = np.array(basins[i]['basin_vertices'])
        all_neigh = np.concatenate(
            [np.array(vert_neigh[basin_v]) for basin_v in basin_verts])
        ridge_verts = all_neigh[vert_label[all_neigh] == j]
        ridges[(i, j)] = {}
        ridges[(i, j)]['ridge_vertices'] = np.unique(ridge_verts)
        # ridge_length is the number of vertices in ridge_vertices
        # it is thus an approximation of the length of
        # the boundary between the two basins
        ridges[(i, j)]['ridge_length'] = len(ridges[(i, j)]['ridge_vertices'])
        # ridge_index is the deepest ridge vertex that is not itself a pit.
        # A pit vertex can appear in ridge_vertices when a shallow basin's pit
        # is adjacent to another basin (e.g. near mask boundaries); selecting
        # it as the ridge point would violate:
        #   basin['pit_index'] != ridge['ridge_index']
        # pit_set is computed once before this loop for efficiency.
        rv = ridges[(i, j)]['ridge_vertices']
        non_pit_rv = rv[~np.isin(rv, list(pit_set))]
        if len(non_pit_rv) > 0:
            candidate_verts = non_pit_rv
        else:
            # Degenerate case: all ridge vertices are pits (can happen near
            # mask boundaries). Flag for post-processing; use full set for now
            # so the ridge entry is complete, but mark it for removal.
            candidate_verts = rv
            degenerate_pairs.append((i, j))
        ridges[(i, j)]['ridge_index'] = candidate_verts[
               np.argmin(vert_depth[candidate_verts])]
        # ridge_depth is the depth of the vertex at ridge_index
        ridges[(i, j)]['ridge_depth'] = float(
                vert_depth[ridges[(i, j)]['ridge_index']])
        # compute depth difference between ridge point and corresponding pits
        diff_i = abs(basins[i]['pit_depth'] - ridges[(i, j)]['ridge_depth'])
        diff_j = abs(basins[j]['pit_depth'] - ridges[(i, j)]['ridge_depth'])
        ridges[(i, j)]['ridge_height_min'] = min(diff_i, diff_j)
        ridges[(i, j)]['ridge_height_max'] = max(diff_i, diff_j)

    # Remove degenerate ridge pairs (all ridge vertices are pits).
    # These arise near mask boundaries where a pit vertex is the only contact
    # point between two basins, making a valid ridge_index impossible.
    # Keeping them would violate basin['pit_index'] != ridge['ridge_index'],
    # so they are dropped from the ridge dict and from adjacency_triu.
    for i, j in degenerate_pairs:
        del ridges[(i, j)]
        pi = label_to_pos[i]
        pj = label_to_pos[j]
        adjacency_triu[pi, pj] = 0

    # adjacency_triu is already indexed by basin position (0..n_basins-1),
    # matching basins_labels order — no further reindexing needed.
    return basins, ridges, adjacency_triu


def get_textures_from_dict(mesh, basins, ridges):
    """
    Return per-vertex label, pit and ridge textures from watershed output.

    Parameters
    ----------
    mesh : trimesh object
    basins : dict, output of watershed()
    ridges : dict, output of watershed()

    Returns
    -------
    atex_labels : numpy array, shape (n_vertices,), dtype int64
        Basin label for each vertex. Vertices excluded by the watershed
        mask (and any unlabelled vertices) retain the initialised value -1.
    atex_pits : numpy array, shape (n_vertices,), dtype int64
        1 at each basin pit vertex, 0 elsewhere.
    atex_ridges : numpy array, shape (n_vertices,), dtype int64
        1 at each ridge_index vertex, 0 elsewhere.
    """
    vert = np.array(mesh.vertices)
    atex_labels = np.full(vert.shape[0], -1, dtype=np.int64)
    atex_pits = np.zeros(vert.shape[0], dtype=np.int64)
    atex_ridges = np.zeros(vert.shape[0], dtype=np.int64)

    for b in basins.keys():
        atex_labels[basins[b]['basin_vertices']] = b
        atex_pits[basins[b]['pit_index']] = 1

    for i, j in ridges:
        atex_ridges[ridges[(i, j)]['ridge_index']] = 1

    return atex_labels, atex_pits, atex_ridges


def get_texture_boundaries_from_dict(mesh, ridges):
    """
        Function that returns the textures from the dictionaries outputs of
    the watershed
    Parameters
    ----------
    mesh
    ridges

    Returns
    -------
    texture_boundaries
    """
    vert = np.array(mesh.vertices)
    # texture of basins boundaries
    atex_ridges_vert = np.zeros(vert.shape[0], dtype=np.int64)

    for i, j in ridges:
        atex_ridges_vert[ridges[(i, j)]['ridge_vertices']] = 1

    return atex_ridges_vert


def get_basins_attribute(basins, attribute='pit_index'):
    """
    get basins attribute as a list across basins.
    Parameters
    ----------
    basins
    attribute

    Returns
    -------

    """
    attr_out = list()
    for label, basin in basins.items():
        attr_out.append(basin[attribute])

    return attr_out


def get_ridges_attribute(ridges, attribute='ridge_index'):
    """
    get ridges attribute as a list across ridgess.
    Parameters
    ----------
    ridges
    attribute

    Returns
    -------

    """
    attr_out = list()
    for ind_tuple, ridge in ridges.items():
        attr_out.append(ridge[attribute])

    return attr_out
