import numpy as np

def frdescp(s):
    """
    Compute Fourier descriptors.
    
    Parameters:
    s : ndarray
        np-by-2 sequence of image coordinates describing a boundary
        
    Returns:
    z : ndarray
        Fourier descriptors
    """
    # Preliminaries
    np_s, nc = s.shape
    if nc != 2:
        raise ValueError('S must be of size np-by-2')
    
    # Ensure even number of points
    if np_s % 2 != 0:
        s = np.vstack([s, s[-1, :]])
        np_s += 1
    
    # Create an alternating sequence of 1s and -1s for centering the transform
    x = np.arange(np_s)
    m = (-1) ** x
    
    # Multiply the input sequence by alternating 1s and -1s to center the transform
    s[:, 0] = m * s[:, 0]
    s[:, 1] = m * s[:, 1]
    
    # Convert coordinates to complex numbers
    s_complex = s[:, 0] + 1j * s[:, 1]
    
    # Compute the descriptors
    z = np.real(np.fft.fft(s_complex))
    
    return z
