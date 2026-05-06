import numpy as np

def graycomatrix_myversion(I, roi_mask, offset=None, NumLevels=8, GrayLimits=None, Symmetric=False):
    """
    Create gray-level co-occurrence matrix with ROI mask consideration.
    
    Parameters:
    I : ndarray
        Input image
    roi_mask : ndarray
        Binary mask defining the region of interest
    offset : array_like, optional
        Offset defining the neighbor positions
    NumLevels : int, optional
        Number of gray levels to use
    GrayLimits : array_like, optional
        Limits for scaling the grayscale values
    Symmetric : bool, optional
        Whether to make the GLCM symmetric
        
    Returns:
    GLCMS : ndarray
        Gray-level co-occurrence matrix
    SI : ndarray
        Scaled version of input image
    """
    # Parse inputs
    if offset is None:
        offset = np.array([[0, 1]])
    
    if GrayLimits is None:
        # Get default gray limits based on image type
        if np.issubdtype(I.dtype, np.bool_):
            GrayLimits = [0, 1]
        elif np.issubdtype(I.dtype, np.integer):
            info = np.iinfo(I.dtype)
            GrayLimits = [info.min, info.max]
        else:  # Float
            GrayLimits = [0, 1]
    
    # Check ROI mask
    if not np.issubdtype(roi_mask.dtype, np.bool_):
        raise ValueError('ROI mask must be logical')
    
    # Scale I so that it contains integers between 1 and NL
    if GrayLimits[1] == GrayLimits[0]:
        SI = np.ones_like(I)
    else:
        slope = NumLevels / (GrayLimits[1] - GrayLimits[0])
        intercept = 1 - (slope * GrayLimits[0])
        SI = np.floor(slope * I + intercept).astype(int)
    
    # Clip values
    SI[SI > NumLevels] = NumLevels
    SI[SI < 1] = 1
    
    numOffsets = offset.shape[0]
    
    if NumLevels != 0:
        # Get row and column indices for all pixels
        s = I.shape
        r, c = np.meshgrid(np.arange(s[0]), np.arange(s[1]), indexing='ij')
        r = r.flatten()
        c = c.flatten()
        
        # Compute GLCMS
        GLCMS = np.zeros((NumLevels, NumLevels, numOffsets))
        
        for k in range(numOffsets):
            GLCMS[:, :, k] = compute_GLCM(r, c, roi_mask, offset[k], SI, NumLevels)
            
            if Symmetric:
                # Reflect GLCM across the diagonal
                GLCMS[:, :, k] = GLCMS[:, :, k] + GLCMS[:, :, k].T
    else:
        GLCMS = np.zeros((0, 0, numOffsets))
    
    return GLCMS, SI

def compute_GLCM(r, c, roi_mask, offset, si, nl):
    """Compute GLCM for a given offset."""
    # Calculate neighbor positions
    r2 = r + offset[0]
    c2 = c + offset[1]
    
    # Get image dimensions
    nRow, nCol = si.shape
    
    # Find indices outside the image boundary
    outside_bounds = (c2 < 0) | (c2 >= nCol) | (r2 < 0) | (r2 >= nRow)
    
    # Create vector of reference pixel values
    v1 = si.flatten()
    roi_label = roi_mask.flatten()
    
    # Remove outside bounds pixels
    v1 = v1[~outside_bounds]
    roi_label = roi_label[~outside_bounds]
    r2 = r2[~outside_bounds]
    c2 = c2[~outside_bounds]
    
    # Get values of neighbor pixels
    indices = r2 * nCol + c2
    valid_indices = (indices >= 0) & (indices < nRow * nCol)
    r2 = r2[valid_indices]
    c2 = c2[valid_indices]
    v1 = v1[valid_indices]
    roi_label = roi_label[valid_indices]
    
    # Use linear indexing to get neighbor values
    indices = r2 * nCol + c2
    v2 = si.flatten()[indices]
    
    # Remove NaN values
    bad = np.isnan(v1) | np.isnan(v2)
    Ind = np.column_stack((v1, v2))
    Ind = Ind[~bad]
    roi_label = roi_label[~bad]
    
    if Ind.size == 0:
        oneGLCM = np.zeros((nl, nl))
    else:
        # Only use pixel pairs within ROI
        roi_pixels = Ind[roi_label, :]
        if roi_pixels.size > 0:
            # Create GLCM
            oneGLCM = np.zeros((nl, nl))
            for i, j in roi_pixels:
                if 1 <= i <= nl and 1 <= j <= nl:
                    oneGLCM[int(i)-1, int(j)-1] += 1
        else:
            oneGLCM = np.zeros((nl, nl))
    
    return oneGLCM
