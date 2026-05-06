import numpy as np

def compute_m(F):
    """
    Compute central moments of an image.
    
    Parameters:
    F : ndarray
        Input image
        
    Returns:
    m : dict
        Dictionary of central moments
    """
    M, N = F.shape
    y, x = np.meshgrid(range(1, M+1), range(1, N+1), indexing='ij')
    
    # Turn x, y, and F into column vectors
    x = x.flatten()
    y = y.flatten()
    F = F.flatten()
    
    # Calculate central moments
    m = {}
    m['m00'] = np.sum(F)
    
    # Protect against divide by zero warnings
    if m['m00'] == 0:
        m['m00'] = np.finfo(float).eps
    
    # Other central moments
    m['m10'] = np.sum(x * F)
    m['m01'] = np.sum(y * F)
    m['m11'] = np.sum(x * y * F)
    m['m20'] = np.sum(x**2 * F)
    m['m02'] = np.sum(y**2 * F)
    m['m30'] = np.sum(x**3 * F)
    m['m03'] = np.sum(y**3 * F)
    m['m12'] = np.sum(x * y**2 * F)
    m['m21'] = np.sum(x**2 * y * F)
    
    return m
