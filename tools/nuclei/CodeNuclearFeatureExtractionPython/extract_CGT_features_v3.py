import numpy as np
import networkx as nx
from scipy.spatial.distance import pdist, squareform
from construct_ccgs_optimized import construct_ccgs_optimized
from fitEllipseToBoundary_jon import fitEllipseToBoundary
from haralick_no_img_v2 import haralick_no_img

def extract_CGT_features_v2(bounds, a=None, r=None):
    """
    Extract Cell Graph Tensor features from nuclear boundaries.
    
    Parameters:
    bounds : list of dict
        List of boundary structures
    a : float
        Alpha parameter for CCG construction
    r : float
        Radius parameter for CCG construction
        
    Returns:
    CGT : ndarray
        CGT features
    c : list
        Co-occurrence matrices
    info : dict
        Parameters used for feature extraction
    feats : list
        Haralick features for each component
    network : ndarray
        Component assignment for each node
    edges : ndarray
        Adjacency matrix of the CCG
    """
    # Set default parameters
    info = {}
    if a is None:
        info['alpha'] = 0.5
    else:
        info['alpha'] = a
    
    if r is None:
        info['radius'] = 0.2
    else:
        info['radius'] = r
    
    info['angle_bin_size'] = 10  # Default: 10 degree bins
    info['angular_adjust'] = 0  # Default: sets <1,0> at 0 degrees
    
    if info['angular_adjust'] >= 180:
        raise ValueError('Please select angular adjustment between 0 and 180')
    
    # Calculate principal axis
    axis = fitEllipseToBoundary(bounds)
    
    # Adjust vectors to all point up
    for j in range(len(axis)):
        if axis[j, 1] < 0:
            axis[j, :] = -axis[j, :]
    
    # Calculate angles from principal axis
    angle_degrees = 180 / np.pi * np.arctan(axis[:, 1] / axis[:, 0]) + 90
    angle_degrees = angle_degrees + info['angular_adjust']
    
    # Entropy of co-occurrence
    w = info['angle_bin_size']  # Width of bin
    discrete_angles = np.floor(angle_degrees / w) * w
    discrete_angles[discrete_angles >= 180] = discrete_angles[discrete_angles >= 180] - 180
    
    # Build graph
    alpha = info['alpha']
    r = info['radius']
    _, _, _, _, edges = construct_ccgs_optimized(bounds, alpha, r)
    
    # Ensure the adjacency matrix is symmetric
    edges = np.maximum(edges, edges.T)
    
    # Ensure no self-loops
    np.fill_diagonal(edges, 0)
    
    # Create graph object
    G = nx.from_numpy_array(edges)
    
    # Check connected components
    components = list(nx.connected_components(G))
    
    # Map components to continuous group numbers
    group = np.zeros(len(bounds), dtype=int)
    for i, comp in enumerate(components, 1):
        for node in comp:
            group[node] = i
    
    # Get component sizes
    binSize = np.array([len(comp) for comp in components])
    
    # If all nodes are in a single connected component
    if max(group) == 1:
        print('Warning: All nodes are in a single connected component. Check edge construction.')
    
    # Co-occurrence calculation and feature extraction
    bin_edges = np.arange(0, 180, w)
    c = []
    feats = []
    infor_measure_1 = np.zeros(max(group))
    
    for ii in range(1, max(group) + 1):
        p = np.zeros((int(180 / w), int(180 / w)))
        neighborhood_angles = discrete_angles[group == ii]
        
        for jj in range(len(bin_edges)):
            for kk in range(jj, len(bin_edges)):
                jj_mask = neighborhood_angles == bin_edges[jj]
                kk_mask = neighborhood_angles == bin_edges[kk]
                
                if np.any(jj_mask) and np.any(kk_mask):
                    if jj != kk:
                        p[jj, kk] = np.sum(jj_mask) * np.sum(kk_mask)
                    else:
                        p[jj, kk] = np.sum(jj_mask)
        
        if np.sum(p) > 0:
            p = p / np.sum(p)  # Normalize co-occurrence matrix
        
        c.append(p)
        feat = haralick_no_img(p)
        feats.append(feat)
        
        if 'val' in feat:
            infor_measure_1[ii-1] = feat['val'][11]  # 12th feature (0-indexed)
        else:
            infor_measure_1[ii-1] = 0
    
    # Remove single gland networks
    temp_network = np.bincount(group)[1:]  # Skip 0 (unassigned)
    group_ind = np.where(temp_network > 1)[0] + 1  # +1 to match group numbers
    
    # Filter out groups with missing features
    valid_groups = []
    for i in range(len(feats)):
        if 'val' in feats[i]:
            valid_groups.append(i + 1)  # +1 to match group numbers
    
    group_ind = np.array([g for g in group_ind if g in valid_groups])
    
    # Create new group indices after pruning
    orig_group_ind = np.sort(group_ind)
    new_group_ind = np.arange(1, len(orig_group_ind) + 1)
    
    # Apply new network indices following network prunes
    network = np.zeros_like(group)
    num_connected_comp = len(new_group_ind)
    
    for j in range(num_connected_comp):
        network[group == orig_group_ind[j]] = new_group_ind[j]
    
    # Get network sizes
    networksize = np.bincount(group)[1:]  # Skip 0 (unassigned)
    
    # Check for total bounds
    total_bounds = np.sum(networksize[networksize > 1])
    print(f'Total bounds for neighborhoods > 1 node: {total_bounds}')
    
    # Calculate CGT features
    CGT = np.zeros(len(feats[0]['names']) * 3)
    
    for k in range(len(feats[0]['names'])):
        feat = []
        for i in range(len(feats)):
            if 'val' in feats[i]:
                # Replicate feature value based on network size
                feat.extend([feats[i]['val'][k]] * networksize[i])
        
        if feat:
            feat = np.array(feat)
            feat = feat[~np.isnan(feat)]
            if len(feat) > 0:
                CGT[k * 3] = np.mean(feat)
                CGT[k * 3 + 1] = np.std(feat)
                CGT[k * 3 + 2] = np.ptp(feat)  # Range (max - min)
            else:
                CGT[k * 3] = 0
                CGT[k * 3 + 1] = 0
                CGT[k * 3 + 2] = 0
        else:
            CGT[k * 3] = 0
            CGT[k * 3 + 1] = 0
            CGT[k * 3 + 2] = 0
    
    # Prepare feature descriptions
    CGTFeatureDescription = []
    modifier = ['mean ', 'standard deviation ', 'range ']
    
    for j in range(len(feats[0]['names'])):
        for i in range(len(modifier)):
            CGTFeatureDescription.append(f"{modifier[i]}tensor {feats[0]['names'][j]}")
    
    return CGT, c, info, feats, network, edges
