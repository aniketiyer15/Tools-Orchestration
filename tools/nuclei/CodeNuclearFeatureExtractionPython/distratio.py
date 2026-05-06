import numpy as np

def distratio(xy):
    """
    Calculate distance ratio for a set of points.
    
    Parameters:
    xy : ndarray
        Matrix containing x and y coordinates
        
    Returns:
    dratio : float
        Distance ratio
    """
    # Get number of points
    n = xy.shape[0]  # Assuming 2 column vectors
    
    # Adjust sampling based on number of points
    if n >= 800:
        k = n / 200
        j = int(k) * 200
        if n - j == 0:
            j = j - 199
        else:
            j = j + 1
        
        s = (j - 1) / 200
        lx = np.zeros((int(s) + 1, 1))
        ly = np.zeros((int(s) + 1, 1))
        
        for i in range(int(s) + 1):
            lx[i, 0] = xy[1 + (i - 1) * 200, 0]
            ly[i, 0] = xy[1 + (i - 1) * 200, 1]
        
        lxy = np.hstack((lx, ly))
    
    elif n > 400 and n < 800:
        k = n / 100
        j = int(k) * 100
        if n - j == 0:
            j = j - 99
        else:
            j = j + 1
        
        s = (j - 1) / 100
        lx = np.zeros((int(s) + 1, 1))
        ly = np.zeros((int(s) + 1, 1))
        
        for i in range(int(s) + 1):
            lx[i, 0] = xy[1 + (i - 1) * 100, 0]
            ly[i, 0] = xy[1 + (i - 1) * 100, 1]
        
        lxy = np.hstack((lx, ly))
    
    elif n <= 400 and n > 10:
        k = n / 10
        j = int(k) * 5
        if n - j >= 51:
            j = j + 51
        else:
            j = j + 1
        
        s = (j - 1) / 5
        lx = np.zeros((int(s) + 1, 1))
        ly = np.zeros((int(s) + 1, 1))
        
        for i in range(int(s) + 1):
            lx[i, 0] = xy[1 + (i - 1) * 5, 0]
            ly[i, 0] = xy[1 + (i - 1) * 5, 1]
        
        lxy = np.hstack((lx, ly))
    
    elif n >= 0 and n <= 10:
        k = n / 1
        j = int(k) * 1
        if n - j >= 51:
            j = j + 51
        
        lx = xy[:, 0].reshape(-1, 1)
        ly = xy[:, 1].reshape(-1, 1)
        lxy = np.hstack((lx, ly))
    
    # Calculate long distances
    dislong = np.zeros(lxy.shape[0] - 1)
    for a in range(lxy.shape[0] - 1):
        dislong[a] = np.sqrt((lx[a, 0] - lx[a+1, 0])**2 + (ly[a, 0] - ly[a+1, 0])**2)
    
    # Calculate short distances
    disshort = np.zeros(j - 1)
    for b in range(j - 1):
        disshort[b] = np.sqrt((xy[b, 0] - xy[b+1, 0])**2 + (xy[b, 1] - xy[b+1, 1])**2)
    
    dl = np.sum(dislong)
    ds = np.sum(disshort)
    dratio = dl / ds
    
    return dratio
