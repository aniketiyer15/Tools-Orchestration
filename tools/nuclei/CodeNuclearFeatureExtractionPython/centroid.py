import numpy as np

def centroid(XY):
    """
    Calculate the area and coordinates of the centroid of a polygonal region.
    
    Parameters:
    XY : ndarray
        n-by-2 matrix whose rows are counterclockwise listed coordinates of vertices
        
    Returns:
    CX, CY : float
        Coordinates of the centroid
    A : float
        Area of the region
    """
    n = XY.shape[0]
    ST = np.vstack([XY[1:], XY[0]])  # Cyclic shift of XY
    UV = ST + XY
    ST = ST - XY  # Sums and differences
    
    CXY = ((3 * np.prod(UV.T) + np.prod(ST.T)) * ST) / 12  # x- and y-moments
    A = np.sum(UV[:, 0] * ST[:, 1] - UV[:, 1] * ST[:, 0]) / 4  # Area
    CXY = CXY / A
    CX = -CXY[0]
    CY = CXY[1]  # Centroid coordinates
    
    A = abs(A)
    
    return CX, CY, A
