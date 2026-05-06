import numpy as np

def fractal_dim(xy):
    """
    Calculate fractal dimension for a set of points.
    
    Parameters:
    xy : ndarray
        Matrix containing x and y coordinates
        
    Returns:
    frac_dim : float
        Fractal dimension
    """
    n = xy.shape[0]  # Assuming 2 column vectors
    
    d = np.zeros(n // 2)
    
    for i in range(1, n // 2 + 1):
        j = n // i
        
        lx = np.zeros((j + 1, 1))
        ly = np.zeros((j + 1, 1))
        
        for s in range(1, j + 1):
            lx[s-1, 0] = xy[1 + (s-1) * i - 1, 0]
            ly[s-1, 0] = xy[1 + (s-1) * i - 1, 1]
        
        lx[j, 0] = xy[n-1, 0]
        ly[j, 0] = xy[n-1, 1]
        
        # Calculate distances
        dislong = np.zeros(lx.shape[0] - 1)
        for a in range(lx.shape[0] - 1):
            dislong[a] = np.sqrt((lx[a, 0] - lx[a+1, 0])**2 + (ly[a, 0] - ly[a+1, 0])**2)
        
        d[i-1] = np.sum(dislong)
    
    # Calculate fractal dimension using logarithmic relationship
    x_range = 1. / np.arange(1, n // 2 + 1)
    eq = np.polyfit(np.log10(x_range), np.log10(d), 1)
    frac_dim = eq[0]
    
    return frac_dim
