import numpy as np
from skimage.feature import graycomatrix, graycoprops
from scipy import ndimage

def haralick_img(img, fg_bg_mask, graylevels, hws, dist, fg_bg):
    """
    Calculate Haralick texture features for an image.
    
    Parameters:
    img : ndarray
        Input image
    fg_bg_mask : ndarray
        Foreground/background mask
    graylevels : int
        Number of gray levels
    hws : int
        Half window size
    dist : int
        Distance for GLCM calculation
    fg_bg : int
        Flag for foreground (1) or background (0)
        
    Returns:
    feats : dict
        Dictionary of Haralick features
    """
    start_time = time.time()
    
    # Define feature names
    feats = {
        'names': [
            'contrast_energy', 'contrast_inverse_moment',
            'contrast_ave', 'contrast_var', 'contrast_entropy',
            'intensity_ave', 'intensity_variance', 'intensity_entropy',
            'entropy', 'energy',
            'correlation',
            'information_measure1', 'information_measure2'
        ],
        'img3': None
    }
    
    # Check image type
    if not np.issubdtype(img.dtype, np.uint16):
        raise TypeError('Data must be uint16')
    
    if np.any((img < 0) | (img > graylevels)):
        raise ValueError('Data values fall outside graylevels')
    
    # Get image dimensions
    nrows, ncols = img.shape[:2]
    nsl = img.shape[2] if img.ndim == 3 else 1
    
    # Initialize output
    feats['img3'] = np.zeros((len(feats['names']), nrows, ncols))
    
    # Determine foreground
    if fg_bg == 1:
        foreground = fg_bg_mask
    elif fg_bg == 0:
        background = fg_bg_mask
        if not np.issubdtype(background.dtype, np.bool_) or background.size == 1:
            background = img == background
        foreground = ~background
    else:
        raise ValueError('fg_bg can only be 1 or 0')
    
    # Set slice index
    s = 1 if img.ndim == 3 else 0
    
    # Z coordinates of window, removing z coords outside of image
    zinds = np.arange(s-1, s+2)
    zinds = zinds[(zinds >= 0) & (zinds < nsl)]
    
    # Process each pixel
    for i in range(nrows):
        # Y coordinates of window, removing y coords outside of image
        yinds = np.arange(i-hws, i+hws+1)
        yinds = yinds[(yinds >= 0) & (yinds < nrows)]
        
        for j in range(ncols):
            if foreground[i, j, s] if foreground.ndim == 3 else foreground[i, j]:
                # X coordinates of window, removing x coords outside of image
                xinds = np.arange(j-hws, j+hws+1)
                xinds = xinds[(xinds >= 0) & (xinds < ncols)]
                
                # Get window
                if img.ndim == 3:
                    win = img[np.ix_(yinds, xinds, zinds)]
                    fgwin = foreground[np.ix_(yinds, xinds, zinds)]
                else:
                    win = img[np.ix_(yinds, xinds)]
                    fgwin = foreground[np.ix_(yinds, xinds)]
                
                # Calculate GLCM
                # Custom GLCM calculation to match MATLAB's graycomtx_3d
                glcm = calculate_custom_glcm(win, graylevels, dist, fgwin)
                
                # Calculate Haralick features from GLCM
                feature_values = calculate_haralick_features(glcm)
                
                # Store feature values
                for k, value in enumerate(feature_values):
                    feats['img3'][k, i, j] = value
        
        # Print progress
        if i % 5 == 0:
            print('.', end='', flush=True)
            
        milestones = np.round(np.linspace(1, nrows, 11)).astype(int)
        milestone_percents = np.arange(0, 101, 10)
        if i in milestones:
            print(f"{milestone_percents[np.where(milestones == i)[0][0]]}%", end='', flush=True)
    
    # Reshape output
    feats['img3'] = np.transpose(feats['img3'], (1, 2, 0))
    
    # Check for invalid values
    if np.any(np.isinf(feats['img3'])) or np.any(np.isnan(feats['img3'])) or np.any(~np.isreal(feats['img3'])):
        ninfs = np.sum(np.isinf(feats['img3']))
        nnans = np.sum(np.isnan(feats['img3']))
        print(f'There are some Infs ({ninfs}) or NaNs ({nnans}) in the feature image.')
    
    print(f"Time taken: {time.time() - start_time:.2f} seconds")
    
    return feats

def calculate_custom_glcm(window, graylevels, distance, mask):
    """Custom GLCM calculation to match MATLAB's graycomtx_3d function."""
    # This is a simplified implementation
    # For a complete implementation, you would need to handle 3D windows and masks
    
    # Flatten the window and mask
    win_flat = window.flatten()
    mask_flat = mask.flatten() if mask is not None else np.ones_like(win_flat, dtype=bool)
    
    # Only consider pixels within the mask
    win_masked = win_flat[mask_flat]
    
    if len(win_masked) <= 1:
        return np.zeros((graylevels, graylevels))
    
    # Create GLCM using scikit-image
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]  # 0, 45, 90, 135 degrees
    glcm = graycomatrix(win_masked.reshape(-1, 1), 
                       [distance], 
                       angles, 
                       levels=graylevels, 
                       symmetric=True, 
                       normed=True)
    
    # Average over all directions
    return np.mean(glcm, axis=2).squeeze()

def calculate_haralick_features(glcm):
    """Calculate Haralick features from GLCM."""
    # Extract indices and values from GLCM
    i_indices, j_indices = np.meshgrid(np.arange(glcm.shape[0]), np.arange(glcm.shape[1]), indexing='ij')
    i_indices = i_indices.flatten()
    j_indices = j_indices.flatten()
    p = glcm.flatten()
    
    # Remove zero entries
    nonzero = p > 0
    i_indices = i_indices[nonzero]
    j_indices = j_indices[nonzero]
    p = p[nonzero]
    
    if len(p) <= 1:
        return [0] * 13  # Return zeros for all features
    
    # Normalize p
    p = p / np.sum(p)
    
    # Calculate marginal probabilities
    px = np.zeros(glcm.shape[0])
    py = np.zeros(glcm.shape[1])
    
    for idx in range(len(p)):
        i, j = i_indices[idx], j_indices[idx]
        px[i] += p[idx]
        py[j] += p[idx]
    
    # Remove zero entries from marginals
    px_indices = np.nonzero(px)[0]
    py_indices = np.nonzero(py)[0]
    px_values = px[px_indices]
    py_values = py[py_indices]
    
    # Calculate features
    # Contrast features
    contrast = np.sum(p * (i_indices - j_indices)**2)
    homogeneity = np.sum(p / (1 + (i_indices - j_indices)**2))
    
    # Calculate mean values
    mu_x = np.sum(px_indices * px_values)
    mu_y = np.sum(py_indices * py_values)
    
    # Calculate correlation
    sigma_x = np.sqrt(np.sum((px_indices - mu_x)**2 * px_values))
    sigma_y = np.sqrt(np.sum((py_indices - mu_y)**2 * py_values))
    
    if sigma_x > 0 and sigma_y > 0:
        correlation = np.sum(p * (i_indices - mu_x) * (j_indices - mu_y)) / (sigma_x * sigma_y)
    else:
        correlation = 0
    
    # Calculate entropy
    entropy = -np.sum(p * np.log2(p + 1e-10))
    energy = np.sum(p**2)
    
    # Additional features
    i_plus_j = i_indices + j_indices
    i_minus_j = i_indices - j_indices
    
    # Create p_x_plus_y
    p_x_plus_y = np.zeros(2 * glcm.shape[0] - 1)
    for idx in range(len(p)):
        p_x_plus_y[i_indices[idx] + j_indices[idx]] += p[idx]
    
    # Create p_x_minus_y
    p_x_minus_y = np.zeros(glcm.shape[0])
    for idx in range(len(p)):
        p_x_minus_y[abs(i_indices[idx] - j_indices[idx])] += p[idx]
    
    # Contrast features
    contrast_energy = np.sum(p_x_minus_y * np.arange(len(p_x_minus_y))**2)
    contrast_inverse_moment = np.sum(p_x_minus_y / (1 + np.arange(len(p_x_minus_y))**2))
    contrast_ave = np.sum(p_x_minus_y * np.arange(len(p_x_minus_y)))
    
    # More calculations would be needed for a complete implementation
    
    # Return an approximation of the 13 Haralick features
    return [
        contrast_energy,
        contrast_inverse_moment,
        contrast_ave,
        contrast,  # Approximation of contrast_var
        -np.sum(p_x_minus_y * np.log2(p_x_minus_y + 1e-10)),  # Approximation of contrast_entropy
        mu_x,  # Approximation of intensity_ave
        sigma_x**2,  # Approximation of intensity_variance
        -np.sum(px_values * np.log2(px_values + 1e-10)),  # Approximation of intensity_entropy
        entropy,
        energy,
        correlation,
        0,  # Placeholder for information_measure1
        0   # Placeholder for information_measure2
    ]
