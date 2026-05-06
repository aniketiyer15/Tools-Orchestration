import numpy as np
import networkx as nx
from scipy.spatial.distance import pdist, squareform
from construct_ccgs_optimized import construct_ccgs_optimized
from custom_conncomp import custom_conncomp

def cluster_graph_features(bounds, edges=None, alpha=None, r=None):
    """
    Calculate cluster graph features for nuclear centroids.
    
    Parameters:
    bounds : list of dict
        List of boundary structures
    edges : ndarray, optional
        Pre-calculated adjacency matrix
    alpha, r : float, optional
        Parameters for CCG construction
        
    Returns:
    feats : list
        List of graph features
    feature_list : list
        Names of the features
    params : dict
        Parameters used for CCG construction
    """
    # Construct CCG if not provided
    params = {}
    if edges is None:
        if alpha is None and r is None:
            _, _, _, _, edges, params = construct_ccgs_optimized(bounds)
        else:
            _, _, _, _, edges, params = construct_ccgs_optimized(bounds, alpha, r)
    
    # 1) Number of Nodes
    N = edges.shape[0]
    feats = [N]
    feature_list = ['Number of Nodes']
    
    # 2) Number of edges
    E = np.sum(edges)
    feats.append(E)
    feature_list.append('Number of Edges')
    
    # 3) Average Degree
    feats.append(E/N)
    feature_list.append('Average Degree')
    
    # Eccentricity calculation
    # Generate distance matrix
    X = np.array([[b['centroid_r'], b['centroid_c']] for b in bounds])
    D = squareform(pdist(X, 'euclidean')) + np.eye(len(X))
    
    # Create sparse distance-weighted edge matrix
    edges_upper = np.triu(edges)
    sym_edges = edges_upper | edges_upper.T
    weighted = sym_edges * D
    
    # Create graph object for shortest path calculation
    G = nx.Graph()
    for i in range(N):
        for j in range(i+1, N):
            if sym_edges[i, j]:
                G.add_edge(i, j, weight=D[i, j])
    
    # Pre-calculate shortest paths
    pathlengths = []
    pathlengths_nonempty = []
    
    # Calculate eccentricity for each node
    eccentricity = []
    
    for i in range(N):
        if i in G:
            try:
                # Calculate shortest paths from node i to all other nodes
                distances = nx.single_source_dijkstra_path_length(G, i)
                pl = [dist for node, dist in distances.items() if node != i and np.isfinite(dist)]
                pathlengths.append(pl)
                if pl:
                    pathlengths_nonempty.append(pl)
                    eccentricity.append(max(pl))
            except:
                pathlengths.append([])
        else:
            pathlengths.append([])
    
    # 4) Average eccentricity
    if eccentricity:
        feats.append(sum(eccentricity)/N)
    else:
        feats.append(0)
    feature_list.append('Average Eccentricity')
    
    # 5) Diameter
    if eccentricity:
        feats.append(max(eccentricity))
    else:
        feats.append(0)
    feature_list.append('Diameter')
    
    # 6) Radius
    if eccentricity:
        feats.append(min(eccentricity))
    else:
        feats.append(0)
    feature_list.append('Radius')
    
    # Eccentricity for largest 90% of path lengths
    pathlengths_nonempty90 = []
    for pl in pathlengths_nonempty:
        if pl:
            pl_sorted = sorted(pl)
            cut_idx = round(0.9 * len(pl_sorted))
            pathlengths_nonempty90.append(pl_sorted[:cut_idx])
    
    eccentricity90 = [max(pl) for pl in pathlengths_nonempty90 if pl]
    
    # 7) Average Eccentricity 90%
    if eccentricity90:
        feats.append(sum(eccentricity90)/N)
    else:
        feats.append(0)
    feature_list.append('Average Eccentricity 90%')
    
    # 8) Diameter 90%
    if eccentricity90:
        feats.append(max(eccentricity90))
    else:
        feats.append(0)
    feature_list.append('Diameter 90%')
    
    # 9) Radius 90%
    if eccentricity90:
        feats.append(min(eccentricity90))
    else:
        feats.append(0)
    feature_list.append('Radius 90%')
    
    # 10) Average Path Length
    total_path_length = sum([sum(pl) for pl in pathlengths if pl])
    total_paths = sum([len(pl) for pl in pathlengths if pl])
    if total_paths > 0:
        feats.append(total_path_length / total_paths)
    else:
        feats.append(0)
    feature_list.append('Average Path Length')
    
    # Clustering coefficients
    # Get connected components
    network, _ = custom_conncomp(sym_edges)
    
    # Calculate clustering coefficients for each component
    unique_networks = np.unique(network)
    En = np.zeros(len(unique_networks))
    kn = np.zeros(len(unique_networks))
    
    for n, net_id in enumerate(unique_networks):
        if net_id > 0:  # Skip component 0 (unassigned)
            nodes = np.where(network == net_id)[0]
            En[n] = np.sum(edges[np.ix_(nodes, nodes)])
            kn[n] = len(nodes)
    
    # 11) Clustering Coefficient C
    Cn = 2 * En / (kn * (kn - 1))
    Cn[np.isnan(Cn)] = 0  # Account for divide by zero
    feats.append(np.sum(Cn) / N)
    feature_list.append('Clustering Coefficient C')
    
    # 12) Clustering Coefficient D
    Dn = 2 * (kn + En) / (kn * (kn + 1))
    Dn[np.isnan(Dn)] = 0
    feats.append(np.sum(Dn) / N)
    feature_list.append('Clustering Coefficient D')
    
    # 13) Clustering Coefficient E
    iso_nodes = np.sum(kn == 1)
    if len(Cn[kn > 1]) > 0 and (N - iso_nodes) > 0:
        feats.append(np.sum(Cn[kn > 1]) / (N - iso_nodes))
    else:
        feats.append(0)
    feature_list.append('Clustering Coefficient E')
    
    # 14) Number of connected components
    feats.append(len(kn[kn > 1]))
    feature_list.append('Number of connected components')
    
    # 15) Giant connected component ratio
    feats.append(np.max(kn) / N)
    feature_list.append('giant connected component ratio')
    
    # 16) Average Connected Component Size
    if len(kn[kn > 1]) > 0:
        feats.append(np.mean(kn[kn > 1]))
    else:
        feats.append(0)
    feature_list.append('average connected component size')
    
    # 17 and 18) Number / Percentage of Isolated Nodes
    feats.append(iso_nodes)
    feature_list.append('number isolated nodes')
    
    feats.append(iso_nodes / N)
    feature_list.append('percentage isolated nodes')
    
    # 19 and 20) Number / Percentage of End points
    feats.append(np.sum(kn == 2))
    feature_list.append('number end nodes')
    
    feats.append(np.sum(kn == 2) / N)
    feature_list.append('percentage end nodes')
    
    # 21 and 22) Number / Percentage of Central points
    central_nodes = np.sum(np.array(eccentricity) == min(eccentricity) if eccentricity else 0)
    feats.append(central_nodes)
    feature_list.append('number central nodes')
    
    feats.append(central_nodes / N)
    feature_list.append('percentage central nodes')
    
    # 23 - 26) Edge length statistics
    edge_lengths = weighted[weighted > 0]
    
    if len(edge_lengths) > 0:
        feats.append(np.mean(edge_lengths))  # Mean edge length
        feats.append(np.std(edge_lengths))   # Standard deviation
        feats.append(scipy.stats.skew(edge_lengths))  # Skewness
        feats.append(scipy.stats.kurtosis(edge_lengths))  # Kurtosis
    else:
        feats.extend([0, 0, 0, 0])
    
    feature_list.append('mean edge length')
    feature_list.append('standard deviation edge length')
    feature_list.append('skewness edge length')
    feature_list.append('kurtosis edge length')
    
    return feats, feature_list
