import numpy as np
from skimage import measure

def bwnuclei2bounds(bwnuclei):
    """
    Convert binary mask to boundary structures.
    
    Parameters:
    bwnuclei : ndarray
        Binary mask image of nuclei
        
    Returns:
    boundsout : list of dict
        List of boundary structures containing coordinates and centroids
    """
    if not np.issubdtype(bwnuclei.dtype, np.bool_):
        if np.max(bwnuclei) > 1:
            nucleibw = bwnuclei > 0.4
        else:
            nucleibw = bwnuclei.astype(bool)
    else:
        nucleibw = bwnuclei
    
    # Fill holes in nuclei
    from scipy import ndimage
    nucleibw = ndimage.binary_fill_holes(nucleibw)
    
    # Get boundaries and labeled regions
    boundaries = measure.find_contours(nucleibw, 0.5)
    labeled_nuclei = measure.label(nucleibw)
    
    # Get region properties
    props = measure.regionprops(labeled_nuclei)
    
    if len(props) > 0:
        # Create boundary structure similar to MATLAB version
        boundsout = []
        for i, prop in enumerate(props):
            centroid_rc = prop.centroid
            boundary = None
            
            # Find matching boundary for this region
            for b in boundaries:
                # Check if boundary belongs to this region
                r, c = np.round(b).astype(int)
                # Ensure coordinates are within image boundaries
                r = np.clip(r, 0, nucleibw.shape[0]-1)
                c = np.clip(c, 0, nucleibw.shape[1]-1)
                if labeled_nuclei[r[0], c[0]] == prop.label:
                    boundary = b
                    break
            
            if boundary is not None:
                bound_struct = {
                    'r': boundary[:, 0].tolist(),
                    'c': boundary[:, 1].tolist(),
                    'centroid_r': centroid_rc[0],
                    'centroid_c': centroid_rc[1]
                }
                boundsout.append(bound_struct)
    else:
        # Return empty boundary if no regions found
        boundsout = [{'r': [], 'c': [], 'centroid_r': [], 'centroid_c': []}]
    
    return boundsout
