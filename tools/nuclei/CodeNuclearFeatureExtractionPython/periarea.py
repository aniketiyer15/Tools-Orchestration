import numpy as np

def periarea(xy, area):
    """
    Calculate perimeter-to-area ratio.
    
    Parameters:
    xy : ndarray
        Matrix containing x and y coordinates
    area : float
        Area of the polygon
        
    Returns:
    paratio : float
        Perimeter to area ratio
    peri : float
        Perimeter length
    """
    n = xy.shape[0]  # nx2 matrix
    
    # Calculate segment lengths
    dist = np.zeros(n-1)
    for i in range(n-1):
        dist[i] = np.sqrt((xy[i, 0] - xy[i+1, 0])**2 + (xy[i, 1] - xy[i+1, 1])**2)
    
    # Calculate length of closing segment
    ld = np.sqrt((xy[n-1, 0] - xy[0, 0])**2 + (xy[n-1, 1] - xy[0, 1])**2)
    
    # Total perimeter
    peri = np.sum(dist) + ld
    
    # Perimeter to area ratio
    paratio = (peri**2) / area
    
    return paratio, peri
