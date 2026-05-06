import numpy as np

def order(c):
    """
    Order coordinates for centroid calculation.
    
    Parameters:
    c : ndarray
        Input coordinates
        
    Returns:
    xy : ndarray
        Ordered coordinates
    """
    ci = c
    xy = np.zeros((ci.shape[1], 2))
    
    for i in range(ci.shape[1]):
        xy[ci.shape[1] - 1 - i, 0] = ci[0, i]
        xy[ci.shape[1] - 1 - i, 1] = ci[1, i]
    
    return xy
