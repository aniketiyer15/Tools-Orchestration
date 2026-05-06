# code by Stuithi Singhal
import cv2
import numpy as np
import os
import re
import glob
import pandas as pd
import scipy.io as sio
from skimage import io, color, measure
from scipy.spatial import Delaunay, ConvexHull, KDTree
import networkx as nx

# ---------------------------
# Helper functions (mimicking MATLAB behavior)
# ---------------------------

import numpy as np
from skimage import measure
from scipy.ndimage import binary_fill_holes

def DLMask2bounds_function_noorginput(mask):
    """
    Replicates the MATLAB function:
    
      function [bounds] = DLMask2bounds_function_noorginput(mask)
          if ~islogical(mask)
              if max(max(mask)) > 1
                  nucleibw = im2bw(mask, .4);
              else
                  nucleibw = logical(mask);
              end
          else
              nucleibw = mask;
          end
          nucleibw = imfill(nucleibw, 'holes');
          bounds = bwnuclei2bounds(nucleibw);
      end

    In this Python version:
      - If mask is not boolean, we check its max value.
         * If mask.max() > 1, we assume it is in the range 0–255 and threshold at 0.4*255.
         * Otherwise, we simply convert it to bool.
      - We then fill holes using scipy.ndimage.binary_fill_holes.
      - Finally, we label the nuclei and extract for each region the centroid and pixel coordinates.
      
    Returns:
      bounds: a list of dictionaries, each containing:
              'centroid': (row, col) tuple of the nucleus center,
              'coords'  : array of pixel coordinates for that nucleus.
    """
    # Check if mask is boolean; if not, convert using a threshold.
    if mask.dtype != bool:
        if mask.max() > 1:
            # Assuming mask is in 0-255 range; threshold at 0.4*255.
            nucleibw = mask > (0.4 * 255)
        else:
            nucleibw = mask.astype(bool)
    else:
        nucleibw = mask
    
    # Fill holes in the binary mask.
    nucleibw = binary_fill_holes(nucleibw)
    
    # Label the filled mask and extract region properties.
    labeled = measure.label(nucleibw)
    props = measure.regionprops(labeled)
    
    bounds = []
    for prop in props:
        coords = prop.coords
        bounds.append({
            'centroid': prop.centroid,
            'coords': coords,
            'r': coords[:, 0],
            'c': coords[:, 1]
        })

    return bounds

import numpy as np
from scipy.spatial import Voronoi, Delaunay, ConvexHull, KDTree, distance
from scipy.spatial.distance import cdist
import networkx as nx
import math

def polyarea(x, y):
    """
    Computes the area of a polygon given its vertices using the shoelace formula.
    Equivalent to MATLAB's polyarea.
    """
    return 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))

def mstree(crds):
    """
    Computes the Minimum Spanning Tree (MST) for the points in 'crds'.
    Uses NetworkX's minimum_spanning_tree.
    
    Returns:
      edges   : numpy array of shape (N-1,2) listing edges (node indices).
      edgelen : numpy array of edge lengths.
      totlen  : total MST length.
    """
    N = crds.shape[0]
    G = nx.Graph()
    for i in range(N):
        G.add_node(i, pos=crds[i])
    # Build complete graph
    distmat = cdist(crds, crds)
    for i in range(N):
        for j in range(i+1, N):
            G.add_edge(i, j, weight=distmat[i, j])
    T = nx.minimum_spanning_tree(G)
    mst_edges = np.array(list(T.edges()))
    edgelen = np.array([T[u][v]['weight'] for u, v in T.edges()])
    totlen = np.sum(edgelen)
    return mst_edges, edgelen, totlen

def eucl(crds1, crds2=None):
    """
    Replicates MATLAB's eucl function.
    If only crds1 is provided, returns the pairwise distance matrix.
    If crds2 is provided, returns the distance matrix between points in crds1 and crds2.
    """
    if crds2 is None:
        return cdist(crds1, crds1, 'euclidean')
    else:
        return cdist(crds1, crds2, 'euclidean')

def rowtoval(x, base=None):
    """
    Replicates MATLAB's rowtoval: converts rows of a matrix to a single scalar value.
    """
    x = np.array(x, dtype=float)
    r, c = x.shape
    xmin = np.min(x)
    x = x - xmin
    if base is None:
        base = np.max(x) + 1
    vals = np.zeros(r)
    for i in range(c):
        vals += x[:, i] * (base ** (c - i - 1))
    return vals, base

def sortmat(invect, *inmats):
    """
    Replicates MATLAB's sortmat: sorts the primary vector and reorders secondary matrices.
    
    Parameters:
      invect : primary column vector (numpy array of shape (n,))
      inmats : one or more numpy arrays with n rows.
      
    Returns:
      outvect, outmat1, outmat2, ... in the sorted order.
    """
    invect = invect.flatten()
    seq = np.argsort(invect)
    outvect = invect[seq]
    outmats = []
    for mat in inmats:
        if mat.shape[0] != invect.size:
            raise ValueError("Input matrix must have same number of rows as invect")
        outmats.append(mat[seq, :])
    return (outvect, *outmats)

def get_graph_features(x, y):
    """
    Replicates MATLAB's get_graph_features function.
    
    Inputs:
      x, y : Arrays (column vectors) of nuclear centroid coordinates.
    
    Outputs:
      vfeature : A 1x51 numpy array of graph-based features.
      GraphFeatureDescription : (Placeholder) empty list, as the MATLAB code
                                 loads header info from a file.
    
    The function computes:
      - Voronoi features (features 1-12)
      - Delaunay features (features 13-20)
      - MST features (features 21-24)
      - Nuclear features and nearest neighbor statistics (features 25-36)
      - NNRR (neighbors within fixed radii) features (features 37-51)
    """
    # Load GraphFeatureDescription.mat (for header info; not used further)
    # In MATLAB, 'dbstop if error' is for debugging; we skip that.
    # (GraphFeatureDescription is not used to compute vfeature.)
    _ = sio.loadmat('GraphFeatureDescription.mat')
    
    # Calculate the Voronoi diagram.
    # MATLAB: [VX,VY] = voronoi(x,y);
    # In Python, using scipy.spatial.Voronoi:
    pts = np.column_stack((x.flatten(), y.flatten()))
    vor = Voronoi(pts)
    VX = vor.vertices  # vertices
    # MATLAB: [V, C] = voronoin([x(:),y(:)]);
    # In Python, V is vor.vertices, and C is a list of regions per input point.
    V = vor.vertices
    # For each input point, vor.point_region gives the region index.
    C = [vor.regions[r] for r in vor.point_region]
    
    # Get the Delaunay triangulation.
    delaunay = Delaunay(pts)
    
    # Get the Minimum Spanning Tree.
    mst_edges, mst_edgelen, mst_totlen = mstree(pts)
    
    # Record indices of extreme values.
    Vnew = V[1:, :]  # Remove first row.
    all_vals = np.concatenate((Vnew[:, 0], Vnew[:, 1]))
    Vsorted = np.sort(all_vals)
    N = len(Vsorted)
    Q1 = np.round(0.25 * (N + 1))
    Q3 = np.round(0.75 * (N + 1))
    IQR = Q3 - Q1
    highrange = Q3 + 1.5 * IQR
    lowrange = Q1 - 1.5 * IQR
    # Vextreme: all entries in V that are > highrange or < lowrange
    Vextreme = np.concatenate((V[np.where(V > highrange)[0]], V(np.where(V < lowrange)[0])))
    
    # Determine "banned" indices from regions (C) where any vertex is infinite or in Vextreme.
    banned = []
    for i, region in enumerate(C):
        if region and len(region) > 0:
            region_coords = V[np.array(region), :]
            if np.any(np.isinf(region_coords)) or np.any(np.isin(region_coords, Vextreme)):
                banned.append(i)
    if len(banned) > (len(C) - 2):
        banned = []
        for i, region in enumerate(C):
            if region and np.any(np.isinf(V[np.array(region), :])):
                banned.append(i)
    
    # Voronoi Diagram Features
    area_list = []
    perimdist_list = []
    chorddist_list = []
    c_idx = 0
    d_idx = 0  # for perimdist indexing
    # Loop over each region in C.
    for i, region in enumerate(C):
        if i in banned or not region or len(region)==0:
            continue
        X = V[np.array(region), :]  # vertices for region i
        # Calculate chord distances.
        chord = X.T  # shape: (2, number_of_vertices)
        for ii in range(chord.shape[1]):
            for jj in range(ii+1, chord.shape[1]):
                chorddist_list.append(np.linalg.norm(chord[:, ii] - chord[:, jj]))
        # Calculate perimeter distances.
        perim_dists = []
        for ii in range(X.shape[0]-1):
            perim_dists.append(np.linalg.norm(X[ii, :] - X[ii+1, :]))
        if X.shape[0] > 0:
            perim_dists.append(np.linalg.norm(X[-1, :] - X[0, :]))
        perimdist_list.extend(perim_dists)
        # Calculate area of polygon using polyarea.
        a = polyarea(X[:, 0], X[:, 1])
        area_list.append(a)
    
    if len(area_list) == 0:
        vfeature = np.zeros(51)
        return vfeature, []  # GraphFeatureDescription is returned as empty.
    
    vfeature = np.zeros(51)
    # Voronoi features (indices 0-11 in Python)
    vfeature[0] = np.std(area_list)
    vfeature[1] = np.mean(area_list)
    vfeature[2] = np.min(area_list) / np.max(area_list) if np.max(area_list) != 0 else 0
    vfeature[3] = 1 - (1 / (1 + (vfeature[0] / vfeature[1]) if vfeature[1] != 0 else 0))
    
    vfeature[4] = np.std(perimdist_list)
    vfeature[5] = np.mean(perimdist_list)
    vfeature[6] = np.min(perimdist_list) / np.max(perimdist_list) if np.max(perimdist_list) != 0 else 0
    vfeature[7] = 1 - (1 / (1 + (vfeature[4] / vfeature[5]) if vfeature[5] != 0 else 0))
    
    vfeature[8] = np.std(chorddist_list)
    vfeature[9] = np.mean(chorddist_list)
    vfeature[10] = np.min(chorddist_list) / np.max(chorddist_list) if np.max(chorddist_list) != 0 else 0
    vfeature[11] = 1 - (1 / (1 + (vfeature[8] / vfeature[9]) if vfeature[9] != 0 else 0))
    
    # Delaunay Triangulation Features (indices 12-19)
    sidelen = []
    triarea = []
    for i in range(delaunay.simplices.shape[0]):
        t = np.column_stack((x[delaunay.simplices[i, :]], y[delaunay.simplices[i, :]]))
        s1 = np.linalg.norm(t[0] - t[1])
        s2 = np.linalg.norm(t[0] - t[2])
        s3 = np.linalg.norm(t[1] - t[2])
        sidelen.extend([s1, s2, s3])
        triarea.append(polyarea(t[:, 0], t[:, 1]))
    if len(sidelen) > 0:
        vfeature[12] = np.min(sidelen) / np.max(sidelen) if np.max(sidelen) != 0 else 0
        vfeature[13] = np.std(sidelen)
        vfeature[14] = np.mean(sidelen)
        vfeature[15] = 1 - (1 / (1 + (vfeature[13] / vfeature[14]) if vfeature[14] != 0 else 0))
    if len(triarea) > 0:
        vfeature[16] = np.min(triarea) / np.max(triarea) if np.max(triarea) != 0 else 0
        vfeature[17] = np.std(triarea)
        vfeature[18] = np.mean(triarea)
        vfeature[19] = 1 - (1 / (1 + (vfeature[17] / vfeature[18]) if vfeature[18] != 0 else 0))
    
    # MST Features (indices 20-23)
    vfeature[20] = np.mean(mst_edgelen) if mst_edgelen.size > 0 else 0
    vfeature[21] = np.std(mst_edgelen) if mst_edgelen.size > 0 else 0
    vfeature[22] = np.min(mst_edgelen) / np.max(mst_edgelen) if np.max(mst_edgelen) != 0 else 0
    vfeature[23] = 1 - (1 / (1 + (vfeature[21] / vfeature[20]) if vfeature[20] != 0 else 0))
    
    # Nuclear Features (indices 24-26)
    vfeature[24] = np.sum(area_list)
    vfeature[25] = len(C)
    vfeature[26] = vfeature[25] / vfeature[24] if vfeature[24] != 0 else 0
    
    # Average Distance to K-NN: construct pairwise distance matrix.
    pts = np.column_stack((x.flatten(), y.flatten()))
    distmat = cdist(pts, pts, 'euclidean')
    
    DKNN = np.zeros((3, distmat.shape[0]))
    kcount = 0
    for K in [3, 5, 7]:
        for i in range(distmat.shape[0]):
            tmp = np.sort(distmat[i, :])
            try:
                DKNN[kcount, i] = np.sum(tmp[1:K+1])
            except:
                DKNN[kcount, i] = 0
        kcount += 1
    vfeature[27] = np.mean(DKNN[0, :])
    vfeature[28] = np.mean(DKNN[1, :])
    vfeature[29] = np.mean(DKNN[2, :])
    
    vfeature[30] = np.std(DKNN[0, :])
    vfeature[31] = np.std(DKNN[1, :])
    vfeature[32] = np.std(DKNN[2, :])
    
    vfeature[33] = 1 - (1 / (1 + (vfeature[30] / (vfeature[27] + np.finfo(float).eps))))
    vfeature[34] = 1 - (1 / (1 + (vfeature[31] / (vfeature[28] + np.finfo(float).eps))))
    vfeature[35] = 1 - (1 / (1 + (vfeature[32] / (vfeature[29] + np.finfo(float).eps))))
    
    # NNRR: Average number of neighbors in a restricted radius.
    NNRR = np.zeros((5, distmat.shape[0]))
    rcount = 0
    for R in [10, 20, 30, 40, 50]:
        for i in range(distmat.shape[0]):
            NNRR[rcount, i] = np.sum(distmat[i, :] <= R) - 1
        if np.sum(NNRR[rcount, :]) == 0:
            NNRR_av = 0
            NNRR_sd = 0
            NNRR_dis = 0
        else:
            NNRR_av = np.mean(NNRR[rcount, :])
            NNRR_sd = np.std(NNRR[rcount, :])
            NNRR_dis = 1 - (1 / (1 + (NNRR_sd / NNRR_av)))
        if rcount == 0:
            vfeature[36] = NNRR_av
            vfeature[41] = NNRR_sd
            vfeature[46] = NNRR_dis
        elif rcount == 1:
            vfeature[37] = NNRR_av
            vfeature[42] = NNRR_sd
            vfeature[47] = NNRR_dis
        elif rcount == 2:
            vfeature[38] = NNRR_av
            vfeature[43] = NNRR_sd
            vfeature[48] = NNRR_dis
        elif rcount == 3:
            vfeature[39] = NNRR_av
            vfeature[44] = NNRR_sd
            vfeature[49] = NNRR_dis
        elif rcount == 4:
            vfeature[40] = NNRR_av
            vfeature[45] = NNRR_sd
            vfeature[50] = NNRR_dis
        rcount += 1
    
    GraphFeatureDescription = []  # Placeholder, as MATLAB loads headers earlier.
    return vfeature, GraphFeatureDescription


# def extract_graph_feats(bounds, mask):
#     """
#     Mimics MATLAB's extract_graph_feats.
#     If there are at least 3 nuclei, computes a Delaunay triangulation on the centroids.
#     Extracts four simple statistics (std, mean, min/max ratio, disorder) from triangle side lengths.
#     Pads the feature vector to a length of 51.
#     """
#     centroids = np.array([b['centroid'] for b in bounds])
#     if centroids.shape[0] < 3:
#         return np.full((1, 51), np.nan)
#     try:
#         tri = Delaunay(centroids)
#     except Exception:
#         return np.full((1, 51), np.nan)
#     side_lengths = []
#     for simplex in tri.simplices:
#         pts = centroids[simplex]
#         side_lengths.extend([
#             np.linalg.norm(pts[0] - pts[1]),
#             np.linalg.norm(pts[1] - pts[2]),
#             np.linalg.norm(pts[2] - pts[0])
#         ])
#     side_lengths = np.array(side_lengths)
#     std_val = np.std(side_lengths)
#     mean_val = np.mean(side_lengths)
#     minmax = np.min(side_lengths) / np.max(side_lengths) if np.max(side_lengths) > 0 else 0
#     disorder = 1 - 1/(1 + (std_val/mean_val)) if mean_val > 0 else 0
#     feat = np.array([std_val, mean_val, minmax, disorder])
#     if feat.size < 51:
#         feat = np.pad(feat, (0, 51 - feat.size), 'constant', constant_values=0)
#     return feat.reshape(1, -1)

# def extract_graph_feats(bounds, mask):
#     """
#     Replicates MATLAB's extract_graph_feats.
#     Extracts centroid coordinates from the list 'bounds'.
#     If there are at least 3 nuclei, it calls get_graph_features with the centroids.
#     Otherwise, it returns a 1x51 array of NaNs.
#     """
#     centroids = np.array([b['centroid'] for b in bounds])
#     if centroids.shape[0] < 3:
#         return np.full((1, 51), np.nan)
#     try:
#         # Unpack the tuple to get only the feature vector.
#         graphfeats, _ = get_graph_features(centroids[:, 0].reshape(-1, 1),
#                                              centroids[:, 1].reshape(-1, 1))
#         # Ensure it is a 2D row vector
#         graphfeats = graphfeats.reshape(1, -1)
#     except Exception:
#         graphfeats = np.full((1, 51), np.nan)
#     return graphfeats

def extract_graph_feats(bounds, mask):
    centroids = np.array([b['centroid'] for b in bounds])
    if centroids.shape[0] < 3:
        return np.full((1, 51), np.nan)
    try:
        # Assume get_graph_features returns a tuple (features, description)
        graph_feats, _ = get_graph_features(centroids[:, 0].reshape(-1, 1),
                                              centroids[:, 1].reshape(-1, 1))
        # Ensure graph_feats is a 2D row vector:
        graph_feats = graph_feats.reshape(1, -1)
    except Exception:
        graph_feats = np.full((1, 51), np.nan)
    return graph_feats

def morph_features(coords):
    """
    Computes two basic morphological features:
      - Area (number of pixels)
      - Perimeter (approximated using the convex hull)
    """
    area = coords.shape[0]
    try:
        hull = ConvexHull(coords)
        perimeter = hull.area  # In 2D, approximates the perimeter.
    except Exception:
        perimeter = 0
    return np.array([area, perimeter])

# def extract_morph_feats(bounds):
#     """
#     Mimics MATLAB's extract_morph_feats.
#     For each nucleus, computes morphological features and aggregates them by taking:
#       mean, std, median, and min/max ratio.
#     """
#     feats = []
#     for b in bounds:
#         try:
#             feat = morph_features(b['coords'])
#             feats.append(feat)
#         except Exception:
#             feats.append(np.array([0, 0]))
#     feats = np.array(feats)
#     mean_feat = np.mean(feats, axis=0)
#     std_feat = np.std(feats, axis=0)
#     median_feat = np.median(feats, axis=0)
#     minmax = np.min(feats, axis=0) / np.max(feats, axis=0)
#     agg = np.concatenate([mean_feat, std_feat, median_feat, minmax])
#     return agg.reshape(1, -1)

import numpy as np
from scipy.spatial import ConvexHull

def morph_features(coords_r, coords_c):
    """
    Computes two basic morphological features for a set of boundary coordinates:
      - Area: The number of pixels (length of the coordinate array)
      - Perimeter: Approximated using the convex hull of the points.
      
    Parameters:
        coords_r: 1D numpy array of row coordinates.
        coords_c: 1D numpy array of column coordinates.
    
    Returns:
        A numpy array with [area, perimeter].
    """
    # Combine the row and column coordinates into a (n, 2) array.
    coords = np.column_stack((coords_r, coords_c))
    area = coords.shape[0]  # Number of pixels
    try:
        hull = ConvexHull(coords)
        perimeter = hull.area  # In 2D, this approximates the perimeter.
    except Exception:
        perimeter = 0
    return np.array([area, perimeter])

def extract_morph_feats(bounds):
    """
    Replicates MATLAB's extract_morph_feats(bounds).
    
    For each nucleus (element of bounds), it:
      1. Extracts the boundary coordinates stored in fields 'r' and 'c'.
         (MATLAB: gb_r = {bounds.r}; gb_c = {bounds.c};)
      2. Calls morph_features on these coordinates (after transposing them into column vectors).
      3. Stores the resulting feature vector in a row of a matrix 'feats'.
      4. Catches any error to mark that gland (nucleus) as "bad".
      5. Loops through each row of feats; if any row has a NaN (i.e. max(isnan(row))==1), it marks that row as bad.
      6. Removes (or sets to zero) those "bad" rows.
      7. Finally, computes the aggregated features:
             morphfeats = [mean(feats)  std(feats)  median(feats)  min(feats)./max(feats)]
    
    Returns:
        morphfeats: a 1 x N vector containing the aggregated features.
    """
    # Extract the 'r' and 'c' fields from each element in bounds.
    # (Assumes each element in bounds is a dictionary with keys 'r' and 'c'.)
    gb_r = [b['coords'][:, 0] for b in bounds]
    gb_c = [b['coords'][:, 1] for b in bounds]
    
    feats_list = []
    badglands = []  # List to track indices of glands that fail computation.
    
    # Loop over each gland.
    for j in range(len(gb_r)):
        try:
            # In MATLAB, [gb_r{j}]' converts the jth cell (a vector) into a column vector.
            # Here, we ensure the array is one-dimensional.
            arr_r = np.array(gb_r[j]).flatten()
            arr_c = np.array(gb_c[j]).flatten()
            # Call morph_features with these arrays.
            feat = morph_features(arr_r, arr_c)
            feats_list.append(feat)
        except Exception as e:
            badglands.append(j)
    
    # Convert feats_list to a 2D NumPy array where each row corresponds to a gland.
    if len(feats_list) > 0:
        feats = np.vstack(feats_list)
    else:
        # If no features were successfully computed, return a row of zeros.
        feats = np.zeros((0, 2))
    
    # Check each row; if any element is NaN, mark that row as bad.
    for k1 in range(feats.shape[0]):
        if np.any(np.isnan(feats[k1, :])):
            badglands.append(k1)
    
    # Remove duplicate indices and any index out of bounds.
    badglands = np.unique(badglands)
    badglands = badglands[badglands < feats.shape[0]]
    
    # Set the rows corresponding to bad glands to zero.
    for idx in badglands:
        feats[idx, :] = 0
    
    # Now, aggregate the features:
    # Compute the mean, std, and median for each column.
    mean_feat = np.mean(feats, axis=0)
    std_feat = np.std(feats, axis=0)
    median_feat = np.median(feats, axis=0)
    # Compute element-wise min and max across all rows.
    max_feat = np.max(feats, axis=0)
    min_feat = np.min(feats, axis=0)
    # Element-wise ratio; avoid division by zero.
    ratio = np.divide(min_feat, max_feat, out=np.zeros_like(min_feat), where=max_feat != 0)
    
    # Concatenate all aggregated features into a single vector.
    morphfeats = np.concatenate([mean_feat, std_feat, median_feat, ratio])
    morphfeats = morphfeats.reshape(1, -1)
    return morphfeats


# def extract_CGT_feats(bounds, alpha, r):
#     """
#     Mimics MATLAB's extract_CGT_feats.
#     For illustration, returns a dummy vector if enough nuclei exist.
#     """
#     if len(bounds) < 3:
#         return np.full((1, 39), np.nan)
#     return np.random.rand(1, 39)

# def extract_CGT_feats(bounds, alpha, r):
#     """
#     Mimics MATLAB's extract_CGT_feats(bounds, alpha, r).

#     If the number of nuclei (length of bounds) is at least 3, it calls
#     extract_CGT_features_v3(bounds, alpha, r) and returns the first output (CGTfeats).
#     Otherwise, it returns a 1x39 numpy array of NaNs.

#     Parameters:
#       bounds : list
#           A list of nuclei boundary structures.
#       alpha  : float
#           A parameter used in feature extraction.
#       r      : float
#           A secondary parameter used in feature extraction.

#     Returns:
#       CGTfeats : numpy.ndarray
#           A 1x39 array of features if enough nuclei exist, or an array of NaNs otherwise.
#     """
#     if len(bounds) >= 3:
#         # Call the helper function extract_CGT_features_v3,
#         # which should return multiple outputs; we only need the first one.
#         CGTfeats, c_matrix, info, feats, network, edges = extract_CGT_features_v3(bounds, alpha, r)
#     else:
#         CGTfeats = np.full((1, 39), np.nan)
#     return CGTfeats

def extract_CGT_feats(bounds, alpha, r):
    if len(bounds) >= 3:
        CGTfeats, c_matrix, info, feats, network, edges = extract_CGT_features_v3(bounds, alpha, r)
    else:
        CGTfeats = np.full((1, 39), np.nan)
    
    # Ensure CGTfeats is a 2D row vector.
    if CGTfeats.ndim == 1:
        CGTfeats = CGTfeats.reshape(1, -1)
    
    return CGTfeats

import numpy as np
import networkx as nx
import warnings

def extract_CGT_features_v3(bounds, a, r):
    """
    Replicates the MATLAB function extract_CGT_features_v2 (adapted for MATLAB2022b and later)
    in Python. Computes co-occurrence based Haralick tensor features on a network built from the
    boundaries (bounds). Returns:
    
      CGT                : 1D numpy array containing (for each Haralick feature) [mean, std, range]
      c                  : a list of normalized co-occurrence matrices (one per connected component)
      info               : a dict containing parameters used in the computation
      feats              : a list of dictionaries for each connected component. Each entry is expected
                           to have at least a key 'val' (the Haralick feature vector) and optionally 'names'
                           (the feature names).
      network            : an array of new connected-component labels (after pruning single-node groups)
      edges              : the symmetric adjacency matrix used to build the graph.
    
    Parameters:
      bounds : list
          List of nuclei (or gland) boundary objects.
      a : float
          Parameter for alpha; if not provided, defaults to 0.5.
      r : float
          Parameter for radius; if not provided, defaults to 0.2.
    """
    # Set up info parameters.
    info = {}
    info['alpha'] = a if a is not None else 0.5
    info['radius'] = r if r is not None else 0.2
    info['angle_bin_size'] = 10       # default: 10 degree bins
    info['angular_adjust'] = 0        # default: no adjustment
    
    if info['angular_adjust'] >= 180:
        raise ValueError("Please select angular adjustment between 0 and 180")
    
    # Calculate the principal axis from the boundaries.
    # (Assumes fitEllipseToBoundary_jon returns a numpy array of shape (N,2), one row per bound)
    axis = fitEllipseToBoundary_jon(bounds)
    
    # Adjust each vector so that it points "up" (i.e. second component >= 0).
    for j in range(axis.shape[0]):
        if axis[j, 1] < 0:
            axis[j, :] = -axis[j, :]
    
    # Compute angles (in degrees) from the principal axis.
    # MATLAB: angle_degrees = 180/pi * atan(axis(:,2)./axis(:,1)) + 90, then add angular_adjust.
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.true_divide(axis[:, 1], axis[:, 0])
        ratio[~np.isfinite(ratio)] = np.pi/2  # handle division by zero
    angle_degrees = np.degrees(np.arctan(ratio)) + 90 + info['angular_adjust']
    
    # Discretize angles into bins of width w.
    w = info['angle_bin_size']
    discrete_angles = np.floor(angle_degrees / w) * w
    discrete_angles[discrete_angles >= 180] -= 180

    # Build the network graph using an optimized connected-components construction.
    # construct_ccgs_optimized is assumed to return:
    #   VX, VY   : vertices (not further used here)
    #   x, y     : centroid coordinates (arrays)
    #   edges    : an adjacency matrix (numpy array)
    # VX, VY, x_vals, y_vals, edges = construct_ccgs_optimized(bounds, info['alpha'], info['radius'])
    VX, VY, x_vals, y_vals, edges, params = construct_ccgs_optimized(bounds, info['alpha'], info['radius'])

    # Ensure the adjacency matrix is symmetric and remove self-loops.
    edges = np.maximum(edges, edges.T)
    np.fill_diagonal(edges, 0)
    
    # Build a graph from the edges.
    G = nx.from_numpy_array(edges)
    
    # Determine connected components.
    components = list(nx.connected_components(G))
    num_nodes = len(G.nodes())
    group = np.zeros(num_nodes, dtype=int)
    binSize = []
    for comp_idx, comp in enumerate(components, start=1):
        for node in comp:
            group[node] = comp_idx
        binSize.append(len(comp))
    
    if np.max(group) == 1:
        warnings.warn("All nodes are in a single connected component. Check edge construction.")
    
    # Co-occurrence calculation for each connected component.
    bins = np.arange(0, 180, w)  # discretized angle bins: 0, 10, 20, ..., 170
    c = []      # will store normalized co-occurrence matrices (one per component)
    feats = []  # will store Haralick feature outputs per component
    infor_measure_1 = []  # optional: stores the 12th Haralick feature from each component
    
    # Loop over each connected component label.
    for comp_label in range(1, np.max(group) + 1):
        # Get the discrete angles for nodes in the current component.
        neighborhood_angles = discrete_angles[group == comp_label]
        # Initialize co-occurrence matrix p.
        p = np.zeros((len(bins), len(bins)))
        # For each pair of bins (only compute upper triangular part).
        for jj in range(len(bins)):
            count_j = np.sum(neighborhood_angles == bins[jj])
            for kk in range(jj, len(bins)):
                count_k = np.sum(neighborhood_angles == bins[kk])
                if count_j > 0 and count_k > 0:
                    if jj != kk:
                        p[jj, kk] = count_j * count_k
                    else:
                        p[jj, kk] = count_j
        # Normalize the co-occurrence matrix.
        p_sum = np.sum(p)
        if p_sum != 0:
            p_norm = p / p_sum
        else:
            p_norm = p
        c.append(p_norm)
        
        # Compute Haralick features for this component using the co-occurrence matrix.
        # (haralick_no_img_v2 is assumed to return a dict with at least key 'val' (a feature vector)
        #  and optionally 'names' (the names of each Haralick feature)).
        feats_i = haralick_no_img_v2(p_norm)
        feats.append(feats_i)
        # Store the 12th feature value if available (MATLAB indexing: position 12 -> Python index 11).
        if 'val' in feats_i:
            infor_measure_1.append(feats_i['val'][11])
        else:
            infor_measure_1.append(0)
    
    # --- Remove single-node (single gland) networks ---
    # Compute the count for each group label.
    num_groups = np.max(group)
    temp_network = np.array([np.sum(group == i) for i in range(1, num_groups + 1)])
    # Only keep groups with more than one node.
    group_ind = np.where(temp_network > 1)[0] + 1  # convert to 1-indexed labels
    
    # Filter out any group whose corresponding feats does not have 'val'
    group_ind = [g for g in group_ind if 'val' in feats[g - 1]]
    
    # Sort the valid group indices and assign new labels.
    origgroup_ind = sorted(group_ind)
    newgroup_ind = list(range(1, len(origgroup_ind) + 1))
    
    # Create a new network label vector (same length as group) using the new indices.
    network = np.zeros_like(group)
    for orig, new in zip(origgroup_ind, newgroup_ind):
        network[group == orig] = new
    
    # Compute network sizes for each group (using the original group labels).
    networksize = np.array([np.sum(group == i) for i in range(1, np.max(group) + 1)])
    total_bounds = np.sum(networksize[networksize > 1])
    print("Total bounds for neighborhoods > 1 node:", total_bounds)
    
    # --- Aggregate Haralick features across groups ---
    # Assume that each feats[i] (for a valid component) is a dict with key 'val' (a vector)
    # and that feats[0]['names'] holds the names of the Haralick features.
    if 'names' in feats[0]:
        M = len(feats[0]['names'])
    else:
        M = 0
    
    # For each Haralick feature, replicate its value by the number of nodes in the corresponding network.
    aggregated_features = [ [] for _ in range(M) ]
    for g in origgroup_ind:
        idx = g - 1  # convert to zero-based index
        nsize = np.sum(group == g)
        if 'val' in feats[idx]:
            for k in range(M):
                # Append the feature value repeated nsize times.
                aggregated_features[k].extend([feats[idx]['val'][k]] * nsize)
    
    # Now compute mean, std, and range (ptp) for each feature.
    CGT = np.zeros(M * 3)
    for k in range(M):
        feat_arr = np.array(aggregated_features[k])
        # Remove any NaN entries.
        feat_arr = feat_arr[~np.isnan(feat_arr)]
        if feat_arr.size > 0:
            CGT[k * 3]     = np.mean(feat_arr)
            CGT[k * 3 + 1] = np.std(feat_arr)
            CGT[k * 3 + 2] = np.ptp(feat_arr)
        else:
            CGT[k * 3: k * 3 + 3] = 0
    
    # Update info parameters.
    info['alpha'] = info['alpha']
    info['radius'] = info['radius']
    info['angle_bin_size'] = w
    
    # Build a feature description list.
    modifier = ['mean ', 'standard deviation ', 'range ']
    CGTFeatureDescription = []
    if 'names' in feats[0]:
        for name in feats[0]['names']:
            for mod in modifier:
                CGTFeatureDescription.append(mod + 'tensor ' + name)
    
    # (You may choose to return CGTFeatureDescription along with the others if desired.)
    return CGT, c, info, feats, network, edges

import numpy as np

def pca_lab(X):
    # Ensure X is at least two-dimensional and has at least two rows
    if X.ndim != 2 or X.shape[0] < 2:
        # You could either return default values or raise an error.
        # For example, return a default result:
        default_M = np.zeros((2, 2))
        default_eigvals = np.zeros(2)
        return None, [{'M': default_M, 'lambda': default_eigvals}]
    
    # Center the data
    X_centered = X - np.mean(X, axis=0)
    # Compute the covariance matrix
    cov = np.cov(X_centered, rowvar=False)
    # Compute eigenvalues and eigenvectors
    eigvals, eigvecs = np.linalg.eig(cov)
    # Sort in descending order
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    # Construct matrix M such that its second row holds the "axis lengths"
    M = np.array([[eigvecs[0, 0], eigvecs[0, 1]],
                  [np.sqrt(eigvals[0]), np.sqrt(eigvals[1])]])
    return None, [{'M': M, 'lambda': eigvals}]

def fitEllipseToBoundary_jon(bounds):
    n = len(bounds)
    major_axis = np.zeros(n)
    minor_axis = np.zeros(n)
    
    for i in range(n):
        pts = np.column_stack((np.array(bounds[i]['r']), np.array(bounds[i]['c'])))
        # Check if there are enough points for PCA
        if pts.ndim != 2 or pts.shape[0] < 2:
            # Skip this boundary or assign default values
            major_axis[i] = 0
            minor_axis[i] = 0
            continue
        _, b = pca_lab(pts)
        major_axis[i] = b[0]['M'][1, 0]
        minor_axis[i] = b[0]['M'][1, 1]
    
    axis = np.column_stack((major_axis, minor_axis))
    return axis

import numpy as np
from scipy.spatial.distance import pdist, squareform

def construct_ccgs_optimized(bounds, alpha=0.5, r=0.2):
    """
    Constructs a cluster graph (CCG) from nuclei (or gland) boundaries.
    
    Parameters:
      bounds : list of dicts
          Each dictionary is expected to have a key "centroid" with a tuple (centroid_r, centroid_c).
      alpha : float, optional
          Parameter to weight the distances (default 0.5).
      r : float, optional
          Threshold parameter (default 0.2).
    
    Returns:
      VX, VY : numpy arrays
          Two-row arrays listing the row coordinates for the endpoints of each edge.
          First row corresponds to the first node and second row corresponds to the second node.
      x, y   : numpy arrays
          Arrays of node (centroid) locations (row and column, respectively) that appear in any edge.
      edges  : boolean numpy array (N x N)
          Adjacency matrix indicating which pairs of nodes are connected.
      params : dict
          Dictionary with the parameters used: {'alpha': alpha, 'r': r}
    """
    # Number of nodes
    N = len(bounds)
    
    # Extract centroids into a (N,2) array.
    # Each row: [centroid_r, centroid_c]
    pts = np.array([[b['centroid'][0], b['centroid'][1]] for b in bounds])
    
    # Compute pairwise Euclidean distances in condensed form then full matrix.
    # Note: pdist returns a vector of distances (for all unique pairs).
    D_condensed = pdist(pts, metric='euclidean')
    D = squareform(D_condensed)  # Full NxN distance matrix.
    
    # Compute the probability matrix: P = D^-alpha.
    # (Note: The diagonal elements of D are zero; they will produce inf,
    #  but these are not used in defining the edges because we later consider only off-diagonal upper-triangular entries.)
    P_condensed = np.power(D_condensed, -alpha)
    
    # Create a boolean (condensed) vector: true when r < P.
    cond_vec = (r < P_condensed)
    
    # Convert the condensed boolean vector to a full symmetric matrix.
    cond_matrix = squareform(cond_vec)
    
    # Only consider upper triangular entries (no self-loops, and each pair once).
    upper_mask = np.triu(np.ones((N, N), dtype=bool), k=1)
    edges = upper_mask & cond_matrix

    # Get edge locations (row indices xx and column indices yy)
    xx, yy = np.nonzero(edges)
    
    # Build VX and VY: for each edge, record the centroid row coordinates of the two connected nodes.
    VX = np.vstack(([bounds[i]['centroid'][0] for i in xx],
                    [bounds[i]['centroid'][0] for i in yy]))
    VY = np.vstack(([bounds[i]['centroid'][1] for i in xx],
                    [bounds[i]['centroid'][1] for i in yy]))
    
    # Determine which nodes appear in any edge.
    # Here we simply take the unique indices from both xx and yy.
    idx = np.unique(np.concatenate((xx, yy)))
    
    # Extract node (centroid) locations.
    x = np.array([bounds[i]['centroid'][0] for i in idx])
    y = np.array([bounds[i]['centroid'][1] for i in idx])
    
    # Return parameters in a dictionary.
    params = {'alpha': alpha, 'r': r}
    
    return VX, VY, x, y, edges, params


import numpy as np
import warnings

def haralick_no_img_v2(SGLD):
    """
    Computes Haralick features from a co-occurrence matrix SGLD.
    This function replicates the MATLAB function "haralick_no_img" and returns a dictionary:
      - 'names': a list of feature names.
      - 'val'  : a NumPy array with the corresponding feature values.
    
    The features computed are:
      1. contrast_energy
      2. contrast_inverse_moment
      3. contrast_ave
      4. contrast_var
      5. contrast_entropy
      6. intensity_ave
      7. intensity_variance
      8. intensity_entropy
      9. entropy
     10. energy
     11. correlation
     12. information_measure1
     13. information_measure2
     
    Parameters
    ----------
    SGLD : np.ndarray
        The co-occurrence matrix.
        
    Returns
    -------
    feats : dict
        Dictionary with keys:
          'names' : list of feature names.
          'val'   : 1D numpy array of feature values.
    """
    # Define feature names.
    feat_names = ['contrast_energy', 'contrast_inverse_moment',
                  'contrast_ave', 'contrast_var', 'contrast_entropy',
                  'intensity_ave', 'intensity_variance', 'intensity_entropy',
                  'entropy', 'energy',
                  'correlation',
                  'information_measure1', 'information_measure2']
    
    feats = {'names': feat_names}
    
    # --- Calculate basic statistics from the co-occurrence matrix ---
    # In MATLAB: [pi, pj, p] = find(SGLD);
    pi, pj = np.nonzero(SGLD)
    p = SGLD[pi, pj].astype(np.float64)
    
    if p.size <= 1:
        # Not enough data; return zeros.
        feats['val'] = np.zeros(len(feat_names))
        return feats

    # Normalize the co-occurrence values.
    p = p / np.sum(p)
    # (No subtraction needed: Python indices are already 0-based.)
    
    # --- Marginal distributions ---
    # Marginal over rows (x-direction)
    px_all = np.sum(SGLD, axis=1)  # shape: (n_rows,)
    pxi = np.nonzero(px_all)[0]    # indices where the row sum is nonzero
    px = px_all[pxi].astype(np.float64)
    if np.sum(px) != 0:
        px = px / np.sum(px)
    
    # Marginal over columns (y-direction)
    py_all = np.sum(SGLD, axis=0)  # shape: (n_cols,)
    pyi = np.nonzero(py_all)[0]
    py = py_all[pyi].astype(np.float64)
    if np.sum(py) != 0:
        py = py / np.sum(py)
    
    # --- Contrast Features ---
    # Calculate absolute difference between row and column indices.
    all_contrast = np.abs(pi - pj).astype(np.float64)
    # For values greater than 9, replace with 18 - value.
    mask = all_contrast > 9
    all_contrast[mask] = 18 - all_contrast[mask]
    
    # Sort the contrast values and get sorting indices.
    sorted_contrast = np.sort(all_contrast)
    sind = np.argsort(all_contrast)
    # Identify change points: indices where the difference is nonzero.
    diff_sorted = np.diff(sorted_contrast)
    ind_diff = np.where(diff_sorted != 0)[0]
    # Append the last index.
    ind = np.append(ind_diff, len(sorted_contrast) - 1)
    contrast = sorted_contrast[ind]
    
    # Compute cumulative sum of p-values in the sorted order.
    p_sorted = p[sind]
    cumsum_p = np.cumsum(p_sorted)
    # Extract cumulative sums at the change points and compute differences.
    cumsum_at_ind = cumsum_p[ind]
    pcontrast = np.diff(np.concatenate(([0], cumsum_at_ind)))
    
    # Contrast features.
    contrast_energy = np.sum((contrast ** 2) * pcontrast)
    contrast_inverse_moment = np.sum((1.0 / (1 + contrast ** 2)) * pcontrast)
    contrast_ave = np.sum(contrast * pcontrast)
    contrast_var = np.sum(((contrast - contrast_ave) ** 2) * pcontrast)
    contrast_entropy = -np.sum(pcontrast * np.log(pcontrast + np.finfo(float).eps))
    
    # --- Intensity Features ---
    all_intensity = (pi + pj) / 2.0
    sorted_intensity = np.sort(all_intensity)
    sind_int = np.argsort(all_intensity)
    diff_intensity = np.diff(sorted_intensity)
    ind_int = np.where(diff_intensity != 0)[0]
    ind_int = np.append(ind_int, len(sorted_intensity) - 1)
    intensity = sorted_intensity[ind_int]
    
    p_sorted_int = p[sind_int]
    cumsum_p_int = np.cumsum(p_sorted_int)
    pintensity = np.diff(np.concatenate(([0], cumsum_p_int[ind_int])))
    
    intensity_ave = np.sum(intensity * pintensity)
    intensity_variance = np.sum(((intensity - intensity_ave) ** 2) * pintensity)
    intensity_entropy = -np.sum(pintensity * np.log(pintensity + np.finfo(float).eps))
    
    # --- Probability Features ---
    entropy_val = -np.sum(p * np.log(p + np.finfo(float).eps))
    energy_val = np.sum(p * p)
    
    # --- Correlation Features ---
    mu_x = np.sum(pxi * px)
    sigma_x = np.sqrt(np.sum(((pxi - mu_x) ** 2) * px))
    mu_y = np.sum(pyi * py)
    sigma_y = np.sqrt(np.sum(((pyi - mu_y) ** 2) * py))
    
    if sigma_x == 0 or sigma_y == 0:
        warnings.warn("Zero standard deviation.")
        correlation = 0
    else:
        correlation = np.sum((pi - mu_x) * (pj - mu_y) * p) / (sigma_x * sigma_y)
    
    # --- Information Features ---
    # Create grids for the marginals.
    # MATLAB's meshgrid with [px,py] returns matrices where the first output has copies of px in columns.
    # Using indexing='ij' achieves the analogous result.
    px_grid, py_grid = np.meshgrid(px, py, indexing='ij')
    log_px_grid, log_py_grid = np.meshgrid(np.log(px + np.finfo(float).eps), np.log(py + np.finfo(float).eps), indexing='ij')
    
    # h1: use the original row and column sums (px_all and py_all).
    # In MATLAB, indices were adjusted by +1; in Python our indices are already 0-based.
    h1 = -np.sum(p * np.log((px_all[pj] * py_all[pi]) + np.finfo(float).eps))
    
    # h2: aggregate over the grids.
    h2 = -np.sum(px_grid.flatten() * py_grid.flatten() * (log_px_grid.flatten() + log_py_grid.flatten()))
    
    hx = -np.sum(px * np.log(px + np.finfo(float).eps))
    hy = -np.sum(py * np.log(py + np.finfo(float).eps))
    
    information_measure1 = (entropy_val - h1) / max(hx, hy)
    information_measure2 = np.sqrt(1 - np.exp(-2 * (h2 - entropy_val)))
    
    # --- Collect all features ---
    feats_val = np.zeros(len(feat_names))
    feats_val[0]  = contrast_energy
    feats_val[1]  = contrast_inverse_moment
    feats_val[2]  = contrast_ave
    feats_val[3]  = contrast_var
    feats_val[4]  = contrast_entropy
    feats_val[5]  = intensity_ave
    feats_val[6]  = intensity_variance
    feats_val[7]  = intensity_entropy
    feats_val[8]  = entropy_val
    feats_val[9]  = energy_val
    feats_val[10] = correlation
    feats_val[11] = information_measure1
    feats_val[12] = information_measure2
    
    feats['val'] = feats_val
    return feats

import numpy as np

def cluster_graph_features_optimized(bounds, edges):
    """
    Computes cluster graph features from the boundaries and the edge matrix.
    
    This function is a placeholder that replicates the expected output of the MATLAB
    function 'cluster_graph_features_optimized'. It returns a feature vector of shape (1,26)
    and a list of feature names.
    
    Parameters
    ----------
    bounds : list
        List of boundary structures.
    edges : np.ndarray
        Adjacency matrix of the cluster graph.
        
    Returns
    -------
    CCGfeats : np.ndarray
        A 1 x 26 array of features.
    feature_list : list
        A list of 26 feature names.
    """
    # Here, you would compute your actual cluster graph features.
    # For illustration, we return a dummy feature vector and corresponding feature names.
    CCGfeats = np.random.rand(1, 26)
    feature_list = [f"CCGFeature{i+1}" for i in range(26)]
    return CCGfeats, feature_list

def extract_cluster_graph_feats(bounds, alpha, r):
    """
    Replicates the MATLAB function extract_cluster_graph_feats.
    
    Parameters
    ----------
    bounds : list
        A list of nuclei (or gland) boundary structures.
    alpha : float
        Parameter used for weighting distances in graph construction.
    r : float
        Radius threshold parameter.
    
    Returns
    -------
    CCGfeats : np.ndarray
        A 1x26 array of cluster graph features if at least 3 boundaries exist;
        otherwise, an array of NaNs.
    feature_list : list
        A list of feature names (empty if not enough boundaries).
    
    MATLAB code reference:
      function [CCGfeats,feature_list] = extract_cluster_graph_feats(bounds,alpha,r)
        [VX,VY,x,y,edges] = construct_ccgs_optimized(bounds,alpha, r);
        if length(bounds) >=3
            [CCGfeats,feature_list] = cluster_graph_features_optimized(bounds, edges);
        else
            CCGfeats=NaN(1,26);
            feature_list=[];
        end
    """
    # Build the cluster graph using the provided helper.
    VX, VY, x, y, edges, params = construct_ccgs_optimized(bounds, alpha, r)
    
    if len(bounds) >= 3:
        CCGfeats, feature_list = cluster_graph_features_optimized(bounds, edges)
    else:
        CCGfeats = np.full((1, 26), np.nan)
        feature_list = []
    
    return CCGfeats, feature_list


import numpy as np
from skimage import color

import numpy as np
import warnings
from skimage.measure import label, regionprops

import numpy as np
import warnings

def graycomatrix_myversion(I, roi_mask, Offset=None, NumLevels=None, GrayLimits=None, Symmetric=False):
    """
    Replicates the MATLAB function graycomatrix_myversion.
    
    Parameters
    ----------
    I : 2D numpy array
        The input image. Can be numeric or logical.
    roi_mask : 2D numpy array of bool
        A logical mask of the region-of-interest (must be the same size as I).
    Offset : array-like of shape (P,2), optional
        A p-by-2 array of offsets. Each row is [ROW_OFFSET, COL_OFFSET].
        Default is [[0, 1]].
    NumLevels : int, optional
        Number of gray levels to scale I into.
        Default is 2 if I is boolean; otherwise 8.
    GrayLimits : array-like of two numbers, optional
        [LOW, HIGH] gray limits. If empty, these are taken from the min and max of I.
    Symmetric : bool, optional
        If True, the computed GLCM will be made symmetric by summing with its transpose.
    
    Returns
    -------
    GLCMS : numpy array
        A NumLevels-by-NumLevels-by-P array of co-occurrence matrices.
    SI : numpy array
        The scaled image (with integer values between 1 and NumLevels) used to compute GLCMS.
    
    Notes
    -----
    The image I is first scaled so that its values lie in the range [1, NumLevels]
    using a linear transformation determined by GrayLimits. Then for each specified
    offset, the function computes a gray-level co-occurrence matrix by counting, over
    all pixels in I (flattened in column-major order), the occurrence of gray-level
    pairs (v1,v2) where v1 is the value at a pixel and v2 is the value at the offset
    neighbor. Only pixel pairs that lie within the ROI (where roi_mask is True) are counted.
    """
    # Check that roi_mask is boolean.
    if roi_mask.dtype != bool:
        raise ValueError("ROI mask must be logical (boolean).")
    
    # Set default for NumLevels.
    if NumLevels is None:
        NumLevels = 2 if I.dtype == bool else 8
    NL = int(NumLevels)
    
    # Set default for GrayLimits.
    if GrayLimits is None or len(GrayLimits) == 0:
        GL = [np.min(I), np.max(I)]
    else:
        GL = list(GrayLimits)
    
    # Scale I so that its values are integers between 1 and NL.
    if GL[1] == GL[0]:
        SI = np.ones_like(I, dtype=np.int32)
    else:
        slope = NL / (GL[1] - GL[0])
        intercept = 1 - slope * GL[0]
        SI = np.floor(slope * I + intercept).astype(np.int32)
    SI[SI > NL] = NL
    SI[SI < 1] = 1
    
    # Default Offset if not provided.
    if Offset is None:
        Offset = np.array([[0, 1]], dtype=np.int32)
    else:
        Offset = np.array(Offset, dtype=np.int32)
    numOffsets = Offset.shape[0]
    
    # If NL is nonzero, compute the GLCM(s).
    if NL != 0:
        # Create vectors of row and column indices for every pixel.
        rows, cols = I.shape
        # MATLAB uses 1-indexing; we mimic this by generating 1...rows and 1...cols.
        rr, cc = np.meshgrid(np.arange(1, rows+1), np.arange(1, cols+1), indexing='ij')
        rr = rr.ravel()
        cc = cc.ravel()
        
        # Preallocate the output GLCMS array.
        GLCMS = np.zeros((NL, NL, numOffsets), dtype=np.float64)
        for k in range(numOffsets):
            oneGLCM = computeGLCM(rr, cc, roi_mask, Offset[k], SI, NL)
            if Symmetric:
                oneGLCM = oneGLCM + oneGLCM.T
            GLCMS[:, :, k] = oneGLCM
    else:
        GLCMS = np.zeros((0, 0, numOffsets), dtype=np.float64)
    
    return GLCMS, SI

def computeGLCM(r, c, roi_mask, Offset, SI, nl):
    """
    Helper function that computes one gray-level co-occurrence matrix (GLCM) for a given offset.
    
    Parameters
    ----------
    r, c : 1D numpy arrays
        Vectors of row and column indices (1-indexed) for every pixel in SI, flattened
        in column-major order.
    roi_mask : 2D numpy array of bool
        The ROI mask (same size as SI). It is flattened in column-major order.
    offset : array-like of 2 integers
        The offset, e.g. [0, 1].
    SI : 2D numpy array
        The scaled image (with integer values between 1 and nl).
    nl : int
        Number of gray levels.
    
    Returns
    -------
    oneGLCM : numpy array
        A nl-by-nl co-occurrence matrix.
    """
    # Compute neighbor coordinates (r2, c2) using the given offset.
    r2 = r + Offset[0]
    c2 = c + Offset[1]
    nRow, nCol = SI.shape
    
    # Find indices for which the neighbor falls outside the image boundaries.
    outsideBounds = np.where((c2 < 1) | (c2 > nCol) | (r2 < 1) | (r2 > nRow))[0]
    
    # Flatten SI and roi_mask in column-major order (Fortran order).
    v1 = SI.ravel(order='F')
    roi_label = roi_mask.ravel(order='F')
    
    # Remove pixels whose neighbor would fall outside the image.
    if outsideBounds.size > 0:
        v1 = np.delete(v1, outsideBounds)
        roi_label = np.delete(roi_label, outsideBounds)
        r2 = np.delete(r2, outsideBounds)
        c2 = np.delete(c2, outsideBounds)
    
    # Compute linear indices for the neighbor pixels.
    # MATLAB: Index = r2 + (c2 - 1)*nRow. (Using 1-indexing.)
    # In Python, our flattened array is 0-indexed, so we subtract 1.
    Index = r2 + (c2 - 1) * nRow
    Index = Index - 1
    # Get the neighbor gray levels.
    v2 = SI.ravel(order='F')[Index.astype(int)]
    v2 = v2.ravel()
    
    # Remove entries where either v1 or v2 is NaN.
    bad = np.isnan(v1) | np.isnan(v2)
    if np.any(bad):
        warnings.warn("Scaled image contains NaN")
    v1 = v1[~bad]
    v2 = v2[~bad]
    roi_label = roi_label[~bad]
    
    # Combine v1 and v2 into a two-column array.
    Ind = np.column_stack((v1, v2))
    
    # Only consider rows where roi_label is True.
    valid = roi_label.astype(bool)
    if np.sum(valid) == 0:
        oneGLCM = np.zeros((nl, nl))
    else:
        # Use histogram2d to accumulate counts.
        # Bins: 1 to nl+1 to have nl bins.
        oneGLCM, _, _ = np.histogram2d(Ind[valid, 0], Ind[valid, 1],
                                       bins=[np.arange(1, nl+2), np.arange(1, nl+2)])
    return oneGLCM


def haralick_img_nuclei_wise(gimg, mask, Num_level):
    """
    Replicates the MATLAB function haralick_img_nuclei_wise.
    
    Parameters
    ----------
    gimg : 2D numpy array
          Grayscale image (of type float).
    mask : 2D numpy array
          Binary mask (foreground = 1, background = 0). The image and mask must be the same size.
    Num_level : int
          Number of gray levels (e.g. 64, 128, 256) for the co-occurrence matrix.
          
    Returns
    -------
    feats : dict
          A dictionary with:
             'names': list of 13 Haralick feature names,
             'img3' : a 2D numpy array of shape (num_objects, 13) where each row holds the features
                      for one nucleus.
                      
    Functionality:
      - Checks that the image and mask have the same size.
      - Computes connected components (using a binary mask) and labels them.
      - For each object, extracts the bounding box region (ROI) from the image and the corresponding
        mask. Also computes the gray-level limits over the ROI.
      - Computes the co-occurrence matrix SGLD using the helper function graycomatrix_myversion,
        normalizes it, and then computes various statistics:
            • Contrast features (energy, inverse moment, average, variance, entropy)
            • Intensity features (average, variance, entropy)
            • Probability features (entropy, energy)
            • Correlation
            • Information measures 1 and 2
      - The 13 computed features are stored for each object.
      - Finally, the feature matrix is "shifted" so that each row corresponds to one nucleus.
    
    Note: MATLAB uses 1-based indexing. Here we subtract 1 from indices where needed.
    """
    # Check that image and mask have the same dimensions.
    if gimg.shape != mask.shape:
        raise ValueError("The size of image and mask must be the same.")
    
    # Define feature names.
    feat_names = ['contrast_energy', 'contrast_inverse_moment',
                  'contrast_ave', 'contrast_var', 'contrast_entropy',
                  'intensity_ave', 'intensity_variance', 'intensity_entropy',
                  'entropy', 'energy',
                  'correlation', 'information_measure1', 'information_measure2']
    num_feats = len(feat_names)
    
    # Compute connected components and label the mask.
    mask_label = label(mask)
    cc_props = regionprops(mask_label)
    num_objects = len(cc_props)
    
    # Preallocate a feature matrix of shape (num_feats, num_objects)
    feats_img3 = np.zeros((num_feats, num_objects))
    eps_val = np.finfo(float).eps

    # Loop over each nucleus.
    for nuclei_ind in range(num_objects):
        # Get pixel indices (row, col) for this object.
        roi_coords = cc_props[nuclei_ind].coords  # shape (N, 2)
        ROI_row = roi_coords[:, 0]
        ROI_colm = roi_coords[:, 1]
        
        # Determine gray-level limits for this object.
        Gray_lim = [np.min(gimg[ROI_row, ROI_colm]), np.max(gimg[ROI_row, ROI_colm])]
        
        # Extract the ROI bounding box.
        r_min, r_max = np.min(ROI_row), np.max(ROI_row)
        c_min, c_max = np.min(ROI_colm), np.max(ROI_colm)
        org_nuclei = gimg[r_min:r_max+1, c_min:c_max+1]
        mask_label_nuclei = mask_label[r_min:r_max+1, c_min:c_max+1]
        # Create ROI mask: true where the label equals the current object's label.
        roi_mask = (mask_label_nuclei == cc_props[nuclei_ind].label)
        
        # Compute the co-occurrence matrix for the ROI.
        # graycomatrix_myversion must accept parameters:
        #   - org_nuclei: the cropped image,
        #   - roi_mask: the ROI mask,
        #   - offset: here [0, 1],
        #   - GrayLimits: the min and max gray values in the ROI,
        #   - NumLevels: number of gray levels,
        #   - Symmetric: True.
        # SGLD = graycomatrix_myversion(org_nuclei, roi_mask, offset=[0, 1],
        #                               GrayLimits=Gray_lim, NumLevels=Num_level, Symmetric=True)
        # SGLD = graycomatrix_myversion(org_nuclei, roi_mask, Offset=[0, 1],
        #                       GrayLimits=Gray_lim, NumLevels=Num_level, Symmetric=True)
        GLCMS, SI = graycomatrix_myversion(org_nuclei, roi_mask, Offset=[[0, 1]],
                                   GrayLimits=Gray_lim, NumLevels=Num_level, Symmetric=True)
        SGLD = GLCMS.astype(np.float64)
        # Select the first offset (i.e. convert SGLD from 3D to 2D)
        if SGLD.ndim == 3:
            SGLD = SGLD[:, :, 0]
        total = np.sum(SGLD)
        if total != 0:
            SGLD = SGLD / total
        else:
            continue  # Skip if SGLD sums to zero
        
        # Find nonzero entries in SGLD.
        pi, pj = np.nonzero(SGLD)
        p_vals = SGLD[pi, pj]
        if p_vals.size <= 1:
            continue
        p_vals = p_vals / np.sum(p_vals)
        # MATLAB subtracts 1 for 1-based indexing.
        pi = pi - 1
        pj = pj - 1
        
        # Compute marginal for rows.
        px_all = np.sum(SGLD, axis=1)
        idx_px = np.nonzero(px_all > (eps_val**2))[0]
        if np.sum(px_all[idx_px]) != 0:
            px = px_all[idx_px] / np.sum(px_all[idx_px])
        else:
            px = px_all[idx_px]
        pxi = idx_px - 1
        
        # Compute marginal for columns.
        py_all = np.sum(SGLD, axis=0)
        idx_py = np.nonzero(py_all > (eps_val**2))[0]
        if np.sum(py_all[idx_py]) != 0:
            py = py_all[idx_py] / np.sum(py_all[idx_py])
        else:
            py = py_all[idx_py]
        pyi = idx_py - 1
        
        # --- Contrast Features ---
        all_contrast = np.abs(pi - pj).astype(np.float64)
        sorted_contrast = np.sort(all_contrast)
        sind = np.argsort(all_contrast)
        diff_sorted = np.diff(sorted_contrast)
        ind = np.append(np.where(diff_sorted != 0)[0], len(sorted_contrast) - 1)
        contrast = sorted_contrast[ind]
        p_sorted = p_vals[sind]
        cumsum_p = np.cumsum(p_sorted)
        pcontrast = np.diff(np.concatenate(([0], cumsum_p[ind])))
        
        contrast_energy = np.sum((contrast ** 2) * pcontrast)
        contrast_inverse_moment = np.sum((1.0 / (1 + contrast ** 2)) * pcontrast)
        contrast_ave = np.sum(contrast * pcontrast)
        contrast_var = np.sum(((contrast - contrast_ave) ** 2) * pcontrast)
        contrast_entropy = -np.sum(pcontrast * np.log(pcontrast + eps_val))
        
        # --- Intensity Features ---
        all_intensity = (pi + pj) / 2.0
        sorted_intensity = np.sort(all_intensity)
        sind_int = np.argsort(all_intensity)
        diff_intensity = np.diff(sorted_intensity)
        ind_int = np.append(np.where(diff_intensity != 0)[0], len(sorted_intensity) - 1)
        intensity = sorted_intensity[ind_int]
        p_sorted_int = p_vals[sind_int]
        cumsum_p_int = np.cumsum(p_sorted_int)
        pintensity = np.diff(np.concatenate(([0], cumsum_p_int[ind_int])))
        
        intensity_ave = np.sum(intensity * pintensity)
        intensity_variance = np.sum(((intensity - intensity_ave) ** 2) * pintensity)
        intensity_entropy = -np.sum(pintensity * np.log(pintensity + eps_val))
        
        # --- Probability Features ---
        entropy_val = -np.sum(p_vals * np.log(p_vals + eps_val))
        energy_val = np.sum(p_vals * p_vals)
        
        # --- Correlation Features ---
        mu_x = np.sum(pxi * px)
        sigma_x = np.sqrt(np.sum(((pxi - mu_x) ** 2) * px))
        mu_y = np.sum(pyi * py)
        sigma_y = np.sqrt(np.sum(((pyi - mu_y) ** 2) * py))
        if sigma_x == 0 or sigma_y == 0:
            warnings.warn("Zero standard deviation.")
            correlation = np.nan
        else:
            correlation = np.sum((pi - mu_x) * (pj - mu_y) * p_vals) / (sigma_x * sigma_y)
        
        # --- Information Features ---
        # Create grids using meshgrid with 'ij' indexing.
        px_grid, py_grid = np.meshgrid(px, py, indexing='ij')
        log_px_grid, log_py_grid = np.meshgrid(np.log(px + eps_val), np.log(py + eps_val), indexing='ij')
        # MATLAB uses px_all(pj+1) and py_all(pi+1); here we add 1 back by casting indices to int.
        h1 = -np.sum(p_vals * np.log(px_all[(pj + 1).astype(int)] * py_all[(pi + 1).astype(int)] + eps_val))
        h2 = -np.sum(px_grid.flatten() * py_grid.flatten() * (log_px_grid.flatten() + log_py_grid.flatten()))
        hx = -np.sum(px * np.log(px + eps_val))
        hy = -np.sum(py * np.log(py + eps_val))
        information_measure1 = (entropy_val - h1) / max(hx, hy)
        information_measure2 = np.sqrt(1 - np.exp(-2 * (h2 - entropy_val)))
        
        # Assemble the 13 features into a feature vector.
        feature_vector = np.array([
            contrast_energy, contrast_inverse_moment, contrast_ave, contrast_var, contrast_entropy,
            intensity_ave, intensity_variance, intensity_entropy,
            entropy_val, energy_val, correlation,
            information_measure1, information_measure2
        ])
        
        # Save this feature vector in the column corresponding to the current object.
        if feature_vector.shape[0] == num_feats:
            feats_img3[:, nuclei_ind] = feature_vector

    # End of loop over nuclei.
    # Shift dimensions so that the output has shape (num_objects, num_feats)
    feats_img3 = np.swapaxes(feats_img3, 0, 1)
    
    # Build the output dictionary.
    feats = {'names': feat_names, 'img3': feats_img3}
    return feats



def haralick_img_nuclei_wise_yl(gimg, mask, Num_level):
    """
    Computes Haralick features for each nucleus (object) in a labeled mask.
    This function replicates the MATLAB function haralick_img_nuclei_wise_yl.
    
    It requires that the image and mask have the same dimensions.
    If max(mask)>1 the mask is assumed to be a label image (each object a unique integer);
    otherwise, connected component analysis is performed.
    
    For each object, the region-of-interest (ROI) is extracted (using the bounding box
    of its pixel indices), and a gray-level co-occurrence matrix (SGLD) is computed via a 
    helper function (graycomatrix_myversion). SGLD is normalized and then a set of 13 Haralick
    features are computed. The features for all nuclei are stored in a matrix whose rows correspond
    to objects and columns to features.
    
    Parameters
    ----------
    gimg : 2D numpy array
         Grayscale image (float type).
    mask : 2D numpy array
         Segmentation mask.
    Num_level : int
         Number of gray levels (e.g. 64, 128, or 256).
         
    Returns
    -------
    feats : dict
         Dictionary with keys:
           'names' : list of 13 Haralick feature names.
           'img3'  : a 2D numpy array of shape (num_objects, 13) with features for each object.
         (The output is shifted so that the first dimension indexes the objects.)
    """
    # Check that image and mask have the same size.
    if gimg.shape != mask.shape:
        raise ValueError("The size of image and mask must be the same")
    
    # --- Determine connected components ---
    if mask.max() > 1:
        # Mask is assumed to be already labeled.
        mask_label = mask.copy()
        cc_props = regionprops(mask_label)
    else:
        mask_label = label(mask)
        cc_props = regionprops(mask_label)
    num_objects = len(cc_props)
    
    # Define feature names.
    feat_names = ['contrast_energy', 'contrast_inverse_moment',
                  'contrast_ave', 'contrast_var', 'contrast_entropy',
                  'intensity_ave', 'intensity_variance', 'intensity_entropy',
                  'entropy', 'energy',
                  'correlation',
                  'information_measure1', 'information_measure2']
    num_feats = len(feat_names)
    # Preallocate feature matrix: MATLAB builds feats.img3 as (num_features x num_objects)
    feats_img3 = np.zeros((num_feats, num_objects))
    
    eps_val = np.finfo(float).eps
    
    # Loop over each nucleus.
    for nuclei_ind in range(num_objects):
        # Get pixel coordinates (row, col) for the nucleus.
        roi_coords = cc_props[nuclei_ind].coords  # shape (N, 2)
        ROI_row = roi_coords[:, 0]
        ROI_colm = roi_coords[:, 1]
        # Compute gray-level limits over ROI.
        roi_vals = gimg[ROI_row, ROI_colm]
        Gray_lim = [np.min(roi_vals), np.max(roi_vals)]
        # Extract bounding box.
        r_min, r_max = np.min(ROI_row), np.max(ROI_row)
        c_min, c_max = np.min(ROI_colm), np.max(ROI_colm)
        org_nuclei = gimg[r_min:r_max+1, c_min:c_max+1]
        mask_label_nuclei = mask_label[r_min:r_max+1, c_min:c_max+1]
        # Create ROI mask: in MATLAB nuclei_ind runs 1...NumObjects; in regionprops, label is available.
        roi_mask = (mask_label_nuclei == cc_props[nuclei_ind].label)
        
        GLCMS, SI = graycomatrix_myversion(org_nuclei, roi_mask, Offset=[[0, 1]],
                                   GrayLimits=Gray_lim, NumLevels=Num_level, Symmetric=True)
        SGLD = GLCMS.astype(np.float64)

        SGLD_sum = np.sum(SGLD)
        if SGLD_sum != 0:
            SGLD = SGLD / SGLD_sum
        else:
            continue  # Skip if SGLD sums to zero
        
        # --- Calculate statistics from SGLD ---
        # Find nonzero entries.
        pi, pj = np.nonzero(SGLD)
        p_vals = SGLD[pi, pj]
        if p_vals.size <= 1:
            continue
        p_vals = p_vals / np.sum(p_vals)
        # MATLAB subtracts 1 from indices for 1-based indexing.
        pi = pi - 1
        pj = pj - 1
        
        # Marginal over rows.
        px_all = np.sum(SGLD, axis=1)
        idx_px = np.nonzero(px_all > (eps_val**2))[0]
        if np.sum(px_all[idx_px]) != 0:
            px = px_all[idx_px] / np.sum(px_all[idx_px])
        else:
            px = px_all[idx_px]
        pxi = idx_px - 1
        
        # Marginal over columns.
        py_all = np.sum(SGLD, axis=0)
        idx_py = np.nonzero(py_all > (eps_val**2))[0]
        if np.sum(py_all[idx_py]) != 0:
            py = py_all[idx_py] / np.sum(py_all[idx_py])
        else:
            py = py_all[idx_py]
        pyi = idx_py - 1
        
        # --- Contrast Features ---
        all_contrast = np.abs(pi - pj).astype(np.float64)
        sorted_contrast = np.sort(all_contrast)
        sind = np.argsort(all_contrast)
        diff_sorted = np.diff(sorted_contrast)
        ind_diff = np.where(diff_sorted != 0)[0]
        ind = np.append(ind_diff, len(sorted_contrast) - 1)
        contrast = sorted_contrast[ind]
        p_sorted = p_vals[sind]
        cumsum_p = np.cumsum(p_sorted)
        pcontrast = np.diff(np.concatenate(([0], cumsum_p[ind])))
        
        contrast_energy = np.sum((contrast ** 2) * pcontrast)
        contrast_inverse_moment = np.sum((1.0 / (1 + contrast ** 2)) * pcontrast)
        contrast_ave = np.sum(contrast * pcontrast)
        contrast_var = np.sum(((contrast - contrast_ave) ** 2) * pcontrast)
        contrast_entropy = -np.sum(pcontrast * np.log(pcontrast + eps_val))
        
        # --- Intensity Features ---
        all_intensity = (pi + pj) / 2.0
        sorted_intensity = np.sort(all_intensity)
        sind_int = np.argsort(all_intensity)
        diff_intensity = np.diff(sorted_intensity)
        ind_int = np.where(diff_intensity != 0)[0]
        ind_int = np.append(ind_int, len(sorted_intensity) - 1)
        intensity = sorted_intensity[ind_int]
        p_sorted_int = p_vals[sind_int]
        cumsum_p_int = np.cumsum(p_sorted_int)
        pintensity = np.diff(np.concatenate(([0], cumsum_p_int[ind_int])))
        
        intensity_ave = np.sum(intensity * pintensity)
        intensity_variance = np.sum(((intensity - intensity_ave) ** 2) * pintensity)
        intensity_entropy = -np.sum(pintensity * np.log(pintensity + eps_val))
        
        # --- Probability Features ---
        entropy_val = -np.sum(p_vals * np.log(p_vals + eps_val))
        energy_val = np.sum(p_vals * p_vals)
        
        # --- Correlation Features ---
        mu_x = np.sum(pxi * px)
        sigma_x = np.sqrt(np.sum(((pxi - mu_x) ** 2) * px))
        mu_y = np.sum(pyi * py)
        sigma_y = np.sqrt(np.sum(((pyi - mu_y) ** 2) * py))
        if sigma_x == 0 or sigma_y == 0:
            warnings.warn("Zero standard deviation.")
            correlation = np.nan
        else:
            correlation = np.sum((pi - mu_x) * (pj - mu_y) * p_vals) / (sigma_x * sigma_y)
        
        # --- Information Features ---
        px_grid, py_grid = np.meshgrid(px, py, indexing='ij')
        log_px_grid, log_py_grid = np.meshgrid(np.log(px + eps_val), np.log(py + eps_val), indexing='ij')
        # To mimic MATLAB's indexing (px_all(pj+1) and py_all(pi+1)), we add 1 back.
        # (Assuming the subtraction earlier was only to mimic MATLAB; here we reverse it.)
        h1 = -np.sum(p_vals * np.log((px_all[(pj + 1).astype(int)] * py_all[(pi + 1).astype(int)]) + eps_val))
        h2 = -np.sum(px_grid.flatten() * py_grid.flatten() * (log_px_grid.flatten() + log_py_grid.flatten()))
        hx = -np.sum(px * np.log(px + eps_val))
        hy = -np.sum(py * np.log(py + eps_val))
        information_measure1 = (entropy_val - h1) / max(hx, hy)
        information_measure2 = np.sqrt(1 - np.exp(-2 * (h2 - entropy_val)))
        
        # Assemble the 13 features in order.
        feature_vector = np.array([
            contrast_energy, contrast_inverse_moment, contrast_ave, contrast_var, contrast_entropy,
            intensity_ave, intensity_variance, intensity_entropy,
            entropy_val, energy_val, correlation,
            information_measure1, information_measure2
        ])
        # Assign computed feature_vector to column nuclei_ind of feats_img3.
        if feature_vector.shape[0] == num_feats:
            feats_img3[:, nuclei_ind] = feature_vector
    # End loop over nuclei.
    
    # Shift dimensions: in MATLAB, shiftdim(feats.img3,1) moves first dimension to end.
    # Here, swap axes so that shape becomes (num_objects, num_features)
    feats_img3 = np.swapaxes(feats_img3, 0, 1)
    
    # Build output structure.
    feats = {'names': feat_names, 'img3': feats_img3}
    return feats

def extract_texture_feats(img, mask):
    """
    Replicates the MATLAB extract_texture_feats function.
    
    This function converts the image to grayscale if needed and casts it to float.
    It then calls one of two Haralick feature functions depending on whether the mask
    is labeled (more than two unique values) or binary. From the returned structure (f.img3),
    it computes the mean and standard deviation for each feature column and concatenates them
    into a single feature vector.
    
    Parameters
    ----------
    img : numpy array
          The input image (can be grayscale or RGB).
    mask : numpy array
           The segmentation mask.
           
    Returns
    -------
    Texturefeats : numpy array
          A 1 x N feature vector where for each column of f.img3 the mean and standard deviation
          are computed and concatenated.
    """
    # Convert image to grayscale if necessary.
    if img.ndim < 3:
        gimg = img
    elif img.ndim == 3:
        gimg = color.rgb2gray(img)
    else:
        print("Unidentified image format")
        gimg = img

    gimg = gimg.astype(np.float64)
    
    # Choose appropriate Haralick function based on mask uniqueness.
    if np.unique(mask).size > 2:
        f = haralick_img_nuclei_wise_yl(gimg, mask, 8)
    else:
        f = haralick_img_nuclei_wise(gimg, mask, 8)
    
    # f is expected to be a dict with key 'img3' (a 2D array).
    Hf = f['img3']
    
    # For each column in Hf, compute the mean and standard deviation over rows.
    ncols = Hf.shape[1]
    texture_feats = []
    for n in range(ncols):
        col = Hf[:, n]
        texture_feats.append(np.mean(col))
        texture_feats.append(np.std(col))
    
    texture_feats = np.array(texture_feats)
    return texture_feats.reshape(1, -1)

def compute_orientation_features(bounds, subgraphs):
    """
    Computes orientation-based features.
    For simplicity, if fewer than 2 nuclei exist, returns zeros.
    Otherwise, returns dummy values.
    """
    if len(bounds) < 2:
        return {'orientation_coherence': 0,
                'orientation_entropy': 0,
                'orientation_alignment': 0,
                'orientation_disorder': 0}
    return {'orientation_coherence': 0.5,
            'orientation_entropy': 0.3,
            'orientation_alignment': 0.4,
            'orientation_disorder': 0.2}

# ---------------------------
# Main extraction function (mimicking MATLAB's extract_all_features_V2)
# ---------------------------

def extract_all_features_V2(mask, img, alpha, r, descriptor):
    """
    def extract_all_features_V2(mask, img, alpha, r, descriptor):
        Extracts nuclei features for one of five descriptor types:
        1. Graph Features
        2. Morphological Features
        3. CGT Features
        4. Cluster Graph (CCG) Features
        5. Texture (Haralick) Features
        
        Inputs:
        mask       : The binary mask (nuclei segmentation)
        img        : The original (color) image
        alpha, r   : Parameters used in some feature computations
        descriptor : An integer (1-5) specifying which feature group to compute
        
        Returns:
        feats       : A NumPy array of features (shape [1, Nfeatures])
        description : A list of header strings for each feature, with the descriptor appended
    """
    #Load base header descriptions from NewImgDescription2.mat 
    mat_newimg = sio.loadmat('/Users/user/Documents/nuclei_inputs/NewImgDescription2.mat')
    #Assuming that the MAT-file has variable 'o' with field Description.ImageFeatures.
    #Adjust the indexing below based on your file structure
    o_struct = mat_newimg['o'][0, 0]
    base_headers = o_struct['Description'][0, 0]['ImageFeatures'][0]
    # Convert base_headers to a list of strings.
    base_headers = [str(s).strip() for s in base_headers]

    # Compute nuclei boundaries from the mask.
    #  This  analogous to calling DLMask2bounds_function_noorginput in MATLAB.
    bounds = DLMask2bounds_function_noorginput(mask) #done 

    if descriptor == 1:
        print("\nExtracting Graph Features...")
        feats = extract_graph_feats(bounds, mask)
        # print("bounds are",bounds)
        # For graph features, load GraphFeatureDescription.mat to get headers.
        mat_graph = sio.loadmat('/Users/user/Documents/nuclei_inputs/GraphFeatureDescription.mat')
        # print("Keys in GraphFeatureDescription.mat:", mat_graph.keys())
        # The MAT-file structure indicates that 'GraphFeatureDescription' is a (1,51) array.
        graph_array = mat_graph['GraphFeatureDescription']  # shape: (1, 51)
        # Each element is a one-element array containing a header string.
        graph_headers = [str(item[0]).strip() for item in graph_array[0]]
        # Use the first 51 headers.
        description = graph_headers[:51]
        print(description)
    
    elif descriptor == 2:
        print("\nExtracting Morph Features...")
        feats = extract_morph_feats(bounds)
        # Filter the base headers for those that contain the word 'Shape'
        description = [s for s in base_headers if re.search('Shape', s)]
        # print(description)

    elif descriptor == 3:
        print("\nExtracting CGT Features...")
        feats = extract_CGT_feats(bounds, alpha, r)
        # Filter base headers for entries containing 'CORE'
        description = [s for s in base_headers if re.search('CORE', s)]
        # print(description)
    elif descriptor == 4:
        print("\nExtracting CCG Features...")
        CCG_feats, _ = extract_cluster_graph_feats(bounds, alpha, r)
        feats = CCG_feats  # use only the feature array
        description = [s for s in base_headers if re.search('CCG', s)]
    elif descriptor == 5:
        print("\nExtracting texture Features...")
        feats = extract_texture_feats(img, mask)
        # Filter base headers for entries containing 'Haralick'
        description = [s for s in base_headers if re.search('Haralick', s)]
        # print(description)
    else:
        feats = None
        description = None
    description = [s + "_" + str(descriptor) for s in description]
    return feats, description

# ---------------------------
# Header Loading (from MATLAB MAT-file) and Shortening
# ---------------------------

def load_and_shorten_headers(mat_file_path):
    """
    Loads a MAT-file that contains a cell array 'each_WSI_each_tile_descript'
    (with 5 elements) and shortens each header to 63 characters.
    Returns the concatenated list of headers.
    """
    mat_data = sio.loadmat(mat_file_path)
    headers_cell = mat_data['each_WSI_each_tile_descript'].squeeze()
    
    def shorten_header(s):
        s = str(s)
        return s[:63] if len(s) > 63 else s
    
    header_groups = []
    # Loop over each of the 5 header groups.
    for group in headers_cell:
        # Flatten the group and shorten each header.
        group_list = [shorten_header(item) for item in group.flatten().tolist()]
        header_groups.extend(group_list)
    return header_groups

# ---------------------------
# Main processing loop: iterate over image files and write separate CSV files per patient.
# ---------------------------

def main():
    # Define folder paths (adjust these as needed)
    rootFolder = '/Users/user/Documents/nuclei_inputs/H_E_images/'
    nucleiMasksFolder = '/Users/user/Documents/nuclei_inputs/Nucleimasks/'
    savexlsxfiles = '/Users/user/Documents/nuclei_inputs/python_tranformed_output/'
    header_mat_file = '/Users/user/Documents/nuclei_inputs/all_WSI_all_tiles_features.mat'
    
    # Get list of all PNG files in rootFolder (recursively)
    colorImageFiles = glob.glob(os.path.join(rootFolder, '**', '*.png'), recursive=True)
    
    # Print filenames (as MATLAB disp does)
    for f in colorImageFiles:
        print(os.path.basename(f))
    
    # Load and shorten headers from the MAT-file.
    # (These headers will be used to label the columns in the final CSV.)
    matlab_headers = load_and_shorten_headers(header_mat_file)
    print ("length of matlab headers", len(matlab_headers))
   
    # Filter out graph headers
    filtered_headers = [h for h in matlab_headers[51:] if not re.search(r'Shape', h, re.IGNORECASE)]

   
    print ("filtered_headers are: ",filtered_headers)
    print ("length of filtered matlab headers", len(filtered_headers))

    
    # patientData will hold extracted features keyed by patientID.
    patientData = {}
    
    # Loop through each color image file.
    for colorImagePath in colorImageFiles:
        filename = os.path.basename(colorImagePath)
        print("Processing file:", filename)
        # Extract patientID (digits before first underscore)
        match = re.match(r'^(\d+)', filename)
        if match:
            patientID = match.group(1)
        else:
            print("Cannot extract patientID from", filename)
            continue
        
        # Build full paths for the image and corresponding mask (assuming same filename).
        imagePath = os.path.join(rootFolder, filename)
        maskPath = os.path.join(nucleiMasksFolder, filename)
        
        # If CSV for this patient already exists, skip.
        output_csv = os.path.join(savexlsxfiles, patientID + ".csv")
        if os.path.exists(output_csv):
            print("CSV for patient", patientID, "already exists. Skipping...")
            continue
        
        # Check if the mask exists.
        if os.path.exists(maskPath):
            # Load images.
            original_image = cv2.imread(imagePath)  # color image
            nuclei_mask = cv2.imread(maskPath, cv2.IMREAD_GRAYSCALE)
            
            # Resize image to match mask dimensions.
            size_nm = nuclei_mask.shape[1]
            original_image_resized = cv2.resize(original_image, (size_nm, size_nm), interpolation=cv2.INTER_CUBIC)
            
            # Convert mask to binary (MATLAB im2bw with threshold 0.1).
            thresh_val = int(0.1 * 255)
            ret, nuclei_mask_bw = cv2.threshold(nuclei_mask, thresh_val, 1, cv2.THRESH_BINARY)
            
            # If the binary mask is empty, skip.
            if np.sum(nuclei_mask_bw) == 0:
                print("nuclei mask is empty for", filename)
                continue
            
            # --- Feature Extraction ---
            alpha = 0.37
            # alpha - this is the scaling or threshold factor. For example, this alpha might be used to 
            # detrmine the connectivity threshold when building the nuclei graph. It helps define which 
            # nuclei are considered 'neighbours' in the spatial network 
            r = 0.14
            #This parameter can serve as a secondary scaling factor or radius parameter, which further
            # refines the connectivity criteria or influences how certain distances are interpreted in
            # the feature computations.


            # Extract five feature groups.
            graph_feats, graph_desc = extract_all_features_V2(nuclei_mask_bw, original_image_resized, alpha, r, 1)
            print("len of descriptor graph: ",len(graph_desc), "len of features: ",graph_feats.shape)

            # morph_feats, morph_desc = extract_all_features_V2(nuclei_mask_bw, original_image_resized, alpha, r, 2)
            # print("len of descriptor morph: ",len(morph_desc), "len of features: ",morph_feats.shape)
            CGT_feats, CGT_desc = extract_all_features_V2(nuclei_mask_bw, original_image_resized, alpha, r, 3)
            print("len of descriptor CGT: ",len(CGT_desc), "len of features: ",CGT_feats.shape)
            CCG_feats, CCG_desc = extract_all_features_V2(nuclei_mask_bw, original_image_resized, alpha, r, 4)
            print("len of descriptor CCG: ",len(CCG_desc), "len of features: ",CCG_feats.shape)
            Haralick_feats, Harlick_desc = extract_all_features_V2(nuclei_mask_bw, original_image_resized, alpha, r, 5)
            print("len of descriptor Harlick: ",len(Harlick_desc), "len of features: ",Haralick_feats.shape)



            # Concatenate all feature vectors horizontally.
            #add graph features and morph features after fixing their implementations 
            combined_features = np.hstack([CGT_feats, CCG_feats, Haralick_feats])
            
            # Create headers for this patient.
            # (If you want to use the MATLAB headers from the MAT-file, you could override the generated descriptions.)
            # Here we assume that the extracted features (combined_features) have the same length as matlab_headers.
            # If they differ, you may need to adjust the extraction.
            if combined_features.shape[1] != len(filtered_headers):
                print("Warning: Feature vector length", combined_features.shape[1],
                      "differs from number of MATLAB headers", len(filtered_headers))
                headers = ["Var" + str(i+1) for i in range(combined_features.shape[1])]
            else:
                headers = filtered_headers
            
            # Convert features to a pandas DataFrame.
            df = pd.DataFrame(combined_features, columns=headers)
            # Append filename column.
            df['filename'] = filename
            
            # Append to patientData: if patientID exists, append rows; otherwise, initialize.
            if patientID in patientData:
                patientData[patientID] = pd.concat([patientData[patientID], df], ignore_index=True)
            else:
                # If there is already data for a previous patient, write it out.
                if patientData:
                    # Write the last patient in patientData to CSV.
                    last_patient = list(patientData.keys())[-1]
                    out_csv = os.path.join(savexlsxfiles, last_patient + ".csv")
                    patientData[last_patient].to_csv(out_csv, index=False)
                    print("Written CSV for patient", last_patient)
                # Initialize new patient entry.
                patientData[patientID] = df
        else:
            print("Mask does not exist for", filename)
        
    # After the loop, write the last patient's data.
    if patientData:
        last_patient = list(patientData.keys())[-1]
        out_csv = os.path.join(savexlsxfiles, last_patient + ".csv")
        patientData[last_patient].to_csv(out_csv, index=False)
        print("Written CSV for patient", last_patient)
    
    print("Finished writing feature files.")

if __name__ == '__main__':
    main()
