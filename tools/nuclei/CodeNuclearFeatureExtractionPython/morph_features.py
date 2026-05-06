import numpy as np
from centroid import centroid
from order import order
from distratio import distratio
from periarea import periarea
from fractal_dim import fractal_dim
from frdescp import frdescp
from bound2im import bound2im
from invmoments import invmoments

def morph_features(x, y):
    """
    Extract morphological features from boundary coordinates.
    
    Parameters:
    x, y : ndarray
        Input coordinates of the boundary points
        
    Returns:
    feats : ndarray
        Feature vector of morphological features
    """
    # Order the coordinates
    xy = order(np.vstack([x, y]))
    
    # Get the centroid and area
    xc, yc, area = centroid(xy)
    x = xy[:, 0]
    y = xy[:, 1]
    
    # Calculate distance from points to centroid
    distance = np.sqrt((x - xc)**2 + (y - yc)**2)
    
    dist_min = np.min(distance)
    dist_max = np.max(distance)
    
    # Get variance and standard deviation
    var = np.var(distance)
    stdv = np.std(distance)
    
    # Calculate maximum area and Area Ratio
    max_area = np.pi * dist_max**2
    Area_Ratio = area / max_area
    
    # Ratio between average distance and maximum distance
    dist_mean = np.mean(distance)
    Dist_Ratio = dist_mean / dist_max
    
    # Normalize distance
    dists = distance / dist_max
    dists_std = np.std(dists)
    dists_var = np.var(dists)
    
    # New distance ratio
    dratio = distratio(xy)
    
    # Area to perimeter ratio
    paratio, peri = periarea(xy, area)
    
    # Smoothness metric
    D = distance
    s = len(D)
    sm = np.zeros(len(D))
    
    for i in range(s):
        if i == 0:
            sm[i] = abs(D[i] - ((D[i+1] + D[s-1]) / 2))
        elif i == s-1:
            sm[i] = abs(D[i] - ((D[0] + D[i-1]) / 2))
        else:
            sm[i] = abs(D[i] - ((D[i+1] + D[i-1]) / 2))
    
    smooth = np.sum(sm)
    
    # Fourier Descriptors of boundary
    z = frdescp(xy)
    fd = z[:10]
    
    # Invariant moments
    B = bound2im(xy)
    phi = invmoments(B)
    
    # Get the fractal dimension
    frac_dim = fractal_dim(xy)
    
    # Combine all features
    feats = np.concatenate([
        [Area_Ratio],
        [Dist_Ratio],
        [dists_std],
        [dists_var],
        [dratio],
        [paratio],
        [smooth],
        phi,
        [frac_dim],
        fd
    ])
    
    return feats
