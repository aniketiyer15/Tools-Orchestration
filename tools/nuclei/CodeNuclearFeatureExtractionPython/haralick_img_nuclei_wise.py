import numpy as np
from scipy import ndimage
from skimage import measure
from graycomatrix_myversion import graycomatrix_myversion

def haralick_img_nuclei_wise(img, mask, num_level):
    """
    Calculate Haralick texture features for each nucleus in the mask.
    
    Parameters:
    img : ndarray
        Input grayscale image
    mask : ndarray
        Binary mask image with nuclei
    num_level : int
        Number of gray levels for GLCM
        
    Returns:
    feats : dict
        Dictionary containing texture features
    """
    mask_size = mask.shape
    img_size = img.shape
    
    if mask_size != img_size:
        raise ValueError('The size of image and mask must be same')
    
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
        'img3': []
    }
    
    # Get connected components
    cc = measure.label(mask)
    # Get region properties to find each nucleus
    props = measure.regionprops(cc)
    
    # For each nucleus
    for nuclei_ind in range(len(props)):
        roi_ind = props[nuclei_ind].coords
        
        # Get the bounding box of the nucleus
        min_row, min_col, max_row, max_col = props[nuclei_ind].bbox
        
        # Get intensity limits
        roi_pixels = img[roi_ind[:, 0], roi_ind[:, 1]]
        gray_lim = [np.min(roi_pixels), np.max(roi_pixels)]
        
        # Extract nucleus region
        org_nuclei = img[min_row:max_row, min_col:max_col]
        mask_label_nuclei = cc[min_row:max_row, min_col:max_col]
        roi_mask = mask_label_nuclei == props[nuclei_ind].label
        
        # Calculate GLCM
        SGLD = graycomatrix_myversion(org_nuclei, roi_mask, offset=[0, 1], 
                                      GrayLimits=gray_lim, NumLevels=num_level, 
                                      Symmetric=True)
        
        SGLD = SGLD.astype(float)
        SGLD = SGLD / np.sum(SGLD)
        
        # Calculate Statistics
        pi, pj, p = np.nonzero(SGLD)
        
        if len(p) <= 1:
            continue
            
        p = p / np.sum(p)
        pi = pi - 1
        pj = pj - 1
        
        # Marginal of x
        px_all = np.sum(SGLD, axis=1)
        pxi = np.nonzero(px_all)[0]
        px = px_all[pxi]
        px = px / np.sum(px)
        pxi = pxi - 1
        
        # Marginal of y
        py_all = np.sum(SGLD, axis=0)
        pyi = np.nonzero(py_all)[0]
        py = py_all[pyi]
        py = py / np.sum(py)
        pyi = pyi - 1
        
        # Calculate Contrast Features
        all_contrast = np.abs(pi - pj)
        sorted_indices = np.argsort(all_contrast)
        sorted_contrast = all_contrast[sorted_indices]
        
        # Find unique contrast values and their counts
        unique_contrast, contrast_counts = np.unique(sorted_contrast, return_counts=True)
        cumulative_p = np.cumsum(p[sorted_indices])
        
        # Extract probability for each contrast value
        pcontrast = np.diff(np.concatenate(([0], cumulative_p[np.cumsum(contrast_counts) - 1])))
        
        contrast_energy = np.sum(unique_contrast**2 * pcontrast)
        contrast_inverse_moment = np.sum((1/(1+unique_contrast**2)) * pcontrast)
        contrast_ave = np.sum(unique_contrast * pcontrast)
        contrast_var = np.sum((unique_contrast - contrast_ave)**2 * pcontrast)
        contrast_entropy = -np.sum(pcontrast * np.log(pcontrast + 1e-10))
        
        # Calculate Intensity Features
        all_intensity = (pi + pj) / 2
        sorted_indices = np.argsort(all_intensity)
        sorted_intensity = all_intensity[sorted_indices]
        
        # Find unique intensity values and their counts
        unique_intensity, intensity_counts = np.unique(sorted_intensity, return_counts=True)
        cumulative_p = np.cumsum(p[sorted_indices])
        
        # Extract probability for each intensity value
        pintensity = np.diff(np.concatenate(([0], cumulative_p[np.cumsum(intensity_counts) - 1])))
        
        intensity_ave = np.sum(unique_intensity * pintensity)
        intensity_variance = np.sum((unique_intensity - intensity_ave)**2 * pintensity)
        intensity_entropy = -np.sum(pintensity * np.log(pintensity + 1e-10))
        
        # Calculate Probability Features
        entropy = -np.sum(p * np.log(p + 1e-10))
        energy = np.sum(p**2)
        
        # Calculate Correlation Features
        mu_x = np.sum(pxi * px)
        sigma_x = np.sqrt(np.sum((pxi - mu_x)**2 * px))
        mu_y = np.sum(pyi * py)
        sigma_y = np.sqrt(np.sum((pyi - mu_y)**2 * py))
        
        if sigma_x == 0 or sigma_y == 0:
            print('Warning: Zero standard deviation.')
            correlation = 0
        else:
            correlation = np.sum((pi - mu_x) * (pj - mu_y) * p) / (sigma_x * sigma_y)
        
        # Calculate Information Features
        px_grid, py_grid = np.meshgrid(px, py)
        log_px_grid, log_py_grid = np.meshgrid(np.log(px + 1e-10), np.log(py + 1e-10))
        
        h1 = -np.sum(p * np.log(px_all[pj + 1] * py_all[pi + 1] + 1e-10))
        h2 = -np.sum(px_grid.flatten() * py_grid.flatten() * (log_px_grid.flatten() + log_py_grid.flatten()))
        hx = -np.sum(px * np.log(px + 1e-10))
        hy = -np.sum(py * np.log(py + 1e-10))
        
        information_measure1 = (entropy - h1) / max(hx, hy)
        information_measure2 = np.sqrt(1 - np.exp(-2 * (h2 - entropy)))
        
        # Store feature values
        feature_values = [
            contrast_energy, contrast_inverse_moment,
            contrast_ave, contrast_var, contrast_entropy,
            intensity_ave, intensity_variance, intensity_entropy,
            entropy, energy,
            correlation,
            information_measure1, information_measure2
        ]
        
        # Add to feature array
        if not feats['img3']:
            feats['img3'] = np.zeros((len(props), len(feats['names'])))
        
        feats['img3'][nuclei_ind, :] = feature_values
    
    # Transpose to match MATLAB output format
    feats['img3'] = feats['img3'].T
    
    return feats
