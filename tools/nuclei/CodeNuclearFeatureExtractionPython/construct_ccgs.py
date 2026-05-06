import numpy as np
from scipy.spatial.distance import pdist, squareform
import time

def construct_ccgs(bounds, alpha=0.5, r=0.2):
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
    print('Constructing the CCG...')
    start_time = time.time()
    
    # Extract centroid coordinates
    centroid_r = np.array([b['centroid_r'] for b in bounds])
    centroid_c = np.array([b['centroid_c'] for b in bounds])
    X = np.vstack([centroid_r, centroid_c])
    
    # Calculate distance matrix
    D = pdist(X.T, 'euclidean')
    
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
    VX = np.vstack([centroid_r[xx], centroid_r[yy]]).T
    VY = np.vstack([centroid_c[xx], centroid_c[yy]]).T
    
    # Get node locations
    unique_idx = np.unique(np.concatenate([xx, yy]))
    x = centroid_r[unique_idx]
    y = centroid_c[unique_idx]
    
    params = {'r': r, 'alpha': alpha}
    
    print(f"Time taken: {time.time() - start_time:.2f} seconds")
    
    return VX, VY, x, y, edges, params
