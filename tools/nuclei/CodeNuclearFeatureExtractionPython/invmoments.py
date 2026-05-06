import numpy as np

def invmoments(F):
    """
    Compute invariant moments of an image.
    
    Parameters:
    F : ndarray
        Input image
        
    Returns:
    phi : ndarray
        Seven-element array containing the moment invariants
    """
    if not isinstance(F, np.ndarray) or not np.isreal(F).all():
        raise ValueError('F must be a 2-D, real, numeric or logical matrix.')
    
    F = F.astype(float)
    m = compute_m(F)
    eta = compute_eta(m)
    phi = compute_phi(eta)
    
    return phi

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

def compute_eta(m):
    """
    Compute normalized central moments.
    
    Parameters:
    m : dict
        Dictionary of central moments
        
    Returns:
    e : dict
        Dictionary of normalized central moments
    """
    # Calculate normalized central moments
    xbar = m['m10'] / m['m00']
    ybar = m['m01'] / m['m00']
    
    e = {}
    e['eta11'] = (m['m11'] - ybar * m['m10']) / m['m00']**2
    e['eta20'] = (m['m20'] - xbar * m['m10']) / m['m00']**2
    e['eta02'] = (m['m02'] - ybar * m['m01']) / m['m00']**2
    e['eta30'] = (m['m30'] - 3 * xbar * m['m20'] + 2 * xbar**2 * m['m10']) / m['m00']**2.5
    e['eta03'] = (m['m03'] - 3 * ybar * m['m02'] + 2 * ybar**2 * m['m01']) / m['m00']**2.5
    e['eta21'] = (m['m21'] - 2 * xbar * m['m11'] - ybar * m['m20'] + 2 * xbar**2 * m['m01']) / m['m00']**2.5
    e['eta12'] = (m['m12'] - 2 * ybar * m['m11'] - xbar * m['m02'] + 2 * ybar**2 * m['m10']) / m['m00']**2.5
    
    return e

def compute_phi(e):
    """
    Compute invariant moments from normalized central moments.
    
    Parameters:
    e : dict
        Dictionary of normalized central moments
        
    Returns:
    phi : ndarray
        Seven-element array of invariant moments
    """
    phi = np.zeros(7)
    
    phi[0] = e['eta20'] + e['eta02']
    phi[1] = (e['eta20'] - e['eta02'])**2 + 4 * e['eta11']**2
    phi[2] = (e['eta30'] - 3 * e['eta12'])**2 + (3 * e['eta21'] - e['eta03'])**2
    phi[3] = (e['eta30'] + e['eta12'])**2 + (e['eta21'] + e['eta03'])**2
    phi[4] = (e['eta30'] - 3 * e['eta12']) * (e['eta30'] + e['eta12']) * ((e['eta30'] + e['eta12'])**2 - 3 * (e['eta21'] + e['eta03'])**2) + \
            (3 * e['eta21'] - e['eta03']) * (e['eta21'] + e['eta03']) * (3 * (e['eta30'] + e['eta12'])**2 - (e['eta21'] + e['eta03'])**2)
    phi[5] = (e['eta20'] - e['eta02']) * ((e['eta30'] + e['eta12'])**2 - (e['eta21'] + e['eta03'])**2) + \
            4 * e['eta11'] * (e['eta30'] + e['eta12']) * (e['eta21'] + e['eta03'])
    phi[6] = (3 * e['eta21'] - e['eta03']) * (e['eta30'] + e['eta12']) * ((e['eta30'] + e['eta12'])**2 - 3 * (e['eta21'] + e['eta03'])**2) + \
            (3 * e['eta12'] - e['eta30']) * (e['eta21'] + e['eta03']) * (3 * (e['eta30'] + e['eta12'])**2 - (e['eta21'] + e['eta03'])**2)
    
    return phi
