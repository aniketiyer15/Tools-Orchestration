# bound2im.py
import numpy as np

def bound2im(b, M=None, N=None, x0=None, y0=None):
    """
    Converts a boundary to an image.
    
    Parameters:
    b : array_like
        An npx2 array containing boundary coordinates
    M, N : int, optional
        Size of the output image
    x0, y0 : int, optional
        Offset coordinates for placement of boundary in the image
    
    Returns:
    B : ndarray
        Binary image with 1s in the locations defined by coordinates in b
    """
    np_b, nc = b.shape
    if np_b < nc:
        b = b.T  # Convert to size np by 2
        np_b, nc = b.shape
    
    # Make sure the coordinates are integers
    x = np.round(b[:, 0]).astype(int)
    y = np.round(b[:, 1]).astype(int)
    
    # Set up the default size parameters
    x = x - np.min(x) + 1
    y = y - np.min(y) + 1
    B = np.zeros((np.max(x), np.max(y)), dtype=bool)
    C = np.max(x) - np.min(x) + 1
    D = np.max(y) - np.min(y) + 1
    
    if M is None and N is None:
        # Use the preceding default values
        pass
    elif M is not None and N is not None:
        if C > M or D > N:
            raise ValueError("The boundary is outside the m-by-n region.")
        # The image size will be MxN. Set up parameters for this
        B = np.zeros((M, N), dtype=bool)
        # Distribute extra rows approx. even between top and bottom
        NR = round((M - C) / 2)
        NC = round((N - C) / 2)  # The same for columns
        x = x + NR  # Offset the boundary to new position
        y = y + NC
    elif x0 is not None and y0 is not None:
        if x0 < 0 or y0 < 0:
            raise ValueError("x0 and y0 must be positive integers.")
        x = x + round(x0) - 1
        y = y + round(y0) - 1
        C = C + x0 - 1
        D = D + y0 - 1
        if C > M or D > N:
            raise ValueError("The shifted boundary is outside of mxn region.")
        B = np.zeros((M, N), dtype=bool)
    else:
        raise ValueError("Incorrect number of inputs.")
    
    # Use advanced indexing to set boundary points to True
    try:
        B[x-1, y-1] = True
    except IndexError:
        # Handle out-of-bounds indices
        valid_indices = (x-1 < B.shape[0]) & (y-1 < B.shape[1]) & (x-1 >= 0) & (y-1 >= 0)
        x_valid, y_valid = x[valid_indices]-1, y[valid_indices]-1
        B[x_valid, y_valid] = True
    
    return B
