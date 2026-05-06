import numpy as np
from skimage import measure
from scipy import ndimage
from graycomatrix_myversion import graycomatrix_myversion

def haralick_img_nuclei_wise_yl(img, mask, num_level):
    """
    Calculate Haralick texture features for each nucleus in a labeled mask.
    
    Parameters:
    img : ndarray
        Input grayscale image
    mask : ndarray
        Labeled mask image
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
    
    # Process labeled mask
    if len(np.unique(mask)) > 2:
        mask_label = mask
        # Get pixel indices for each label
        props = measure.regionprops(mask_label)
        cc_PixelIdxList = [p.coords for p in props if len(p.coords) > 0]
        
        # Create a structure similar to MATLAB's bwconncomp
        cc = {
            'PixelIdxList': cc_PixelIdxList,
            'NumObjects': len(cc_PixelIdxList)
        }
    else:
        # Binary mask
        cc = measure.label(mask, connectivity=2)
        cc_props = measure.regionprops(cc)
        cc = {
            'PixelIdxList': [p.coords for p in cc_props],
            'NumObjects': len(cc_props)
        }
    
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
        'img3': np.zeros((cc['NumObjects'], len(feats['names'])))
    }
    
    # For each nucleus
    for nuclei_ind in range(cc['NumObjects']):
        roi_coords = cc['PixelIdxList'][nuclei_ind]
        
        if len(roi_coords) < 2:
            continue
            
        roi_rows, roi_cols = roi_coords[:, 0], roi_coords[:, 1]
        ROI_row, ROI_colm = roi_rows, roi_cols
        
        # Get intensity limits
        roi_pixels = img[ROI_row, ROI_colm]
        Gray_lim = [np.min(roi_pixels), np.max(roi_pixels)]
        
        # Extract nucleus region
        min_row, min_col = np.min(ROI_row), np.min(ROI_colm)
        max_row, max_col = np.max(ROI_row), np.max(ROI_colm)
        
        org_nuclei = img[min_row:max_row+1, min_col:max_col+1]
        mask_label_nuclei = mask[min_row:max_row+1, min_col:max_col+1]
        roi_mask = mask_label_nuclei == mask[ROI_row[0], ROI_colm[0]]
        
        # Calculate GLCM
        SGLD = graycomatrix_myversion(org_nuclei, roi_mask, offset=[[0, 1]], 
                                      GrayLimits=Gray_lim, NumLevels=num_level, 
                                      Symmetric=True)[0]
        
        SGLD = SGLD.astype(float)
        SGLD = SGLD / np.sum(SGLD)
        
        # Calculate Statistics
        pi, pj = np.nonzero(SGLD)
        p = SGLD[pi, pj]
        
        if len(p) <= 1:
            continue
            
        p = p / np.sum(p)
        pi = pi - 0
        pj = pj - 0
        
        # Marginal of x
        px_all = np.sum(SGLD, axis=1)
        pxi = np.nonzero(px_all)[0]
        px = px_all[pxi]
        px = px / np.sum(px)
        pxi = pxi - 0
        
        # Marginal of y
        py_all = np.sum(SGLD, axis=0)
        pyi = np.nonzero(py_all)[0]
        py = py_all[pyi]
        py = py / np.sum(py)
        pyi = pyi - 0
        
        # Calculate Contrast Features
        all_contrast = np.abs(pi - pj)
        sorted_indices = np.argsort(all_contrast)
        sorted_contrast = all_contrast[sorted_indices]
        
        # Find unique contrast values and indices of changes
        diff_indices = np.where(np.diff(sorted_contrast) > 0)[0]
        diff_indices = np.append(diff_indices, len(sorted_contrast) - 1)
        contrast = sorted_contrast[diff_indices]
        
        # Calculate probabilities for each contrast value
        pcontrast = np.zeros(len(contrast))
        prev_idx = 0
        for i, idx in enumerate(diff_indices):
            pcontrast[i] = np.sum(p[sorted_indices[prev_idx:idx+1]])
            prev_idx = idx + 1
        
        contrast_energy = np.sum(contrast**2 * pcontrast)
        contrast_inverse_moment = np.sum((1/(1+contrast**2)) * pcontrast)
        contrast_ave = np.sum(contrast * pcontrast)
        contrast_var = np.sum((contrast - contrast_ave)**2 * pcontrast)
        contrast_entropy = -np.sum(pcontrast * np.log(pcontrast + 1e-10))
        
        # Calculate Intensity Features
        all_intensity = (pi + pj) / 2
        sorted_indices = np.argsort(all_intensity)
        sorted_intensity = all_intensity[sorted_indices]
        
        # Find unique intensity values and indices of changes
        diff_indices = np.where(np.diff(sorted_intensity) > 0)[0]
        diff_indices = np.append(diff_indices, len(sorted_intensity) - 1)
        intensity = sorted_intensity[diff_indices]
        
        # Calculate probabilities for each intensity value
        pintensity = np.zeros(len(intensity))
        prev_idx = 0
        for i, idx in enumerate(diff_indices):
            pintensity[i] = np.sum(p[sorted_indices[prev_idx:idx+1]])
            prev_idx = idx + 1
        
        intensity_ave = np.sum(intensity * pintensity)
        intensity_variance = np.sum((intensity - intensity_ave)**2 * pintensity)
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
            correlation = np.nan
        else:
            correlation = np.sum((pi - mu_x) * (pj - mu_y) * p) / (sigma_x * sigma_y)
        
        # Calculate Information Features
        h1 = -np.sum(p * np.log(px_all[pj] * py_all[pi] + 1e-10))
        
        # Create meshgrid of px and py
        px_grid, py_grid = np.meshgrid(px, py)
        log_px_grid, log_py_grid = np.meshgrid(np.log(px + 1e-10), np.log(py + 1e-10))
        h2 = -np.sum(px_grid.flatten() * py_grid.flatten() * (log_px_grid.flatten() + log_py_grid.flatten()))
        
        hx = -np.sum(px * np.log(px + 1e-10))
        hy = -np.sum(py * np.log(py + 1e-10))
        
        information_measure1 = (entropy - h1) / max(hx, hy)
        information_measure2 = np.sqrt(1 - np.exp(-2 * (h2 - entropy)))
        
        # Store features
        feature_values = [
            contrast_energy, contrast_inverse_moment,
            contrast_ave, contrast_var, contrast_entropy,
            intensity_ave, intensity_variance, intensity_entropy,
            entropy, energy,
            correlation,
            information_measure1, information_measure2
        ]
        
        for k in range(len(feats['names'])):
            feats['img3'][nuclei_ind, k] = feature_values[k]
    
    return feats
