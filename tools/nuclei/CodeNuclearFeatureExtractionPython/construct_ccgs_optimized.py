import numpy as np
from scipy.spatial.distance import pdist, squareform

def construct_ccgs_optimized(bounds, alpha=0.5, r=0.2):
    """
    Construct cell cluster graphs (CCGs).
    
    Parameters:
    bounds : list of dict
        List of boundary structures
    alpha : float
        Alpha parameter for CCG construction
    r : float
        Radius parameter for CCG construction
        
    Returns:
    VX, VY : ndarray
        Edge coordinates for the CCG
    x, y : ndarray
        Node coordinates
    edges : ndarray
        Adjacency matrix of the CCG
    params : dict
        Parameters used for CCG construction
    """
    # Extract centroid coordinates
    X = np.array([[b['centroid_r'], b['centroid_c']] for b in bounds])
    
    # Calculate distance matrix
    D = pdist(X, 'euclidean')
    
    # Calculate probability matrix
    P = D ** -alpha
    
    # Create a mask for the upper triangular part of the matrix
    n = len(bounds)
    mask = np.triu(np.ones((n, n), dtype=bool), 1)
    
    # Define edges based on threshold r
    edges = mask & (squareform(r < P))
    
    # Get edge locations
    xx, yy = np.where(edges)
    
    # Create edge coordinate arrays
    VX = np.vstack([
        np.array([bounds[i]['centroid_r'] for i in xx]),
        np.array([bounds[i]['centroid_r'] for i in yy])
    ])
    
    VY = np.vstack([
        np.array([bounds[i]['centroid_c'] for i in xx]),
        np.array([bounds[i]['centroid_c'] for i in yy])
    ])
    
    # Get node locations
    idx = np.unique(np.column_stack([xx, yy]).flatten())
    x = np.array([bounds[i]['centroid_r'] for i in idx])
    y = np.array([bounds[i]['centroid_c'] for i in idx])
    
    params = {'r': r, 'alpha': alpha}
    
    return VX, VY, x, y, edges, params
