import numpy as np

def rescale_range(I, N1, N2, rangedata=None):
    """
    Rescale data into a specified range.
    
    Parameters:
    I : ndarray
        Input array
    N1, N2 : float
        Output range limits
    rangedata : ndarray, optional
        Optional external data range reference
        
    Returns:
    Iout : ndarray
        Rescaled array
    N2high : float, optional
        Maximum value in output
    """
    # Convert input to float
    I = I.astype(float)
    
    # Calculate data range
    if rangedata is not None:
        rangedata = rangedata.astype(float)
        datarange = np.max(rangedata) - np.min(rangedata)
    else:
        datarange = np.max(I) - np.min(I)
    
    # Rescale if range is greater than machine precision
    if datarange > np.finfo(float).eps:
        wantedrange = N2 - N1
        Iout = N1 + (I - np.min(I)) / (datarange / wantedrange)
    else:
        Iout = N2 * I / np.max(I) if np.max(I) > 0 else np.zeros_like(I)
    
    N2high = np.max(Iout)
    
    return Iout, N2high
