import numpy as np
from pca_lab import pca_lab

def fitEllipseToBoundary(bounds):
    """
    Calculate the axes of an ellipse fit to a boundary for a set of objects.
    
    Parameters:
    bounds : list of dict
        List of boundary structures with r and c coordinates
        
    Returns:
    axis : ndarray
        Array containing major and minor axes for each object
    """
    major_axis = np.zeros(len(bounds))
    minor_axis = np.zeros(len(bounds))
    
    for i in range(len(bounds)):
        # Stack coordinates for PCA
        boundary_points = np.column_stack([bounds[i]['r'], bounds[i]['c']])
        
        if len(boundary_points) < 2:
            # Skip if not enough points
            continue
            
        try:
            # Apply PCA to find principal axes
            _, b = pca_lab(boundary_points)
            
            # Extract major and minor axes from PCA result
            major_axis[i] = b[0]['M'][1, 0]  # First principal component
            minor_axis[i] = b[0]['M'][1, 1]  # Second principal component
        except:
            # In case of error, set to default values
            major_axis[i] = 0
            minor_axis[i] = 0
    
    # Combine axes
    axis = np.column_stack([major_axis, minor_axis])
    
    return axis
