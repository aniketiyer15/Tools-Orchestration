import numpy as np

def haralick_no_img(SGLD):
    """
    Calculate Haralick texture features from a pre-computed GLCM.
    
    Parameters:
    SGLD : ndarray
        Gray-level co-occurrence matrix
        
    Returns:
    feats : dict
        Dictionary of Haralick texture features
    """
    feats = {
        'names': [
            'contrast_energy', 'contrast_inverse_moment',
            'contrast_ave', 'contrast_var', 'contrast_entropy',
            'intensity_ave', 'intensity_variance', 'intensity_entropy',
            'entropy', 'energy',
            'correlation',
            'information_measure1', 'information_measure2'
        ]
    }
    
    # Find non-zero elements in the GLCM
    pi, pj = np.nonzero(SGLD)
    p = SGLD[pi, pj]
    
    if len(p) <= 1:
        feats['val'] = np.zeros(len(feats['names']))
        return feats
    
    # Normalize the co-occurrence matrix and adjust angles
    p = p / np.sum(p)
    pi = pi.astype(float)
    pj = pj.astype(float)
    
    # Marginal of x
    px_all = np.sum(SGLD, axis=1)
    pxi = np.nonzero(px_all)[0]
    px = px_all[pxi]
    px = px / np.sum(px)
    
    # Marginal of y
    py_all = np.sum(SGLD, axis=0)
    pyi = np.nonzero(py_all)[0]
    py = py_all[pyi]
    py = py / np.sum(py)
    
    # Calculate Contrast Features
    all_contrast = np.abs(pi - pj)
    
    # Ensure contrast values are properly wrapped (for angle-based matrices)
    all_contrast[all_contrast > 9] = 18 - all_contrast[all_contrast > 9]
    
    # Sort contrasts and calculate probabilities
    sorted_indices = np.argsort(all_contrast)
    sorted_contrast = all_contrast[sorted_indices]
    
    # Find unique contrast values and accumulate probabilities
    unique_contrast, indices = np.unique(sorted_contrast, return_index=True)
    indices = np.append(indices, len(sorted_contrast))
    
    pcontrast = np.zeros(len(unique_contrast))
    for i in range(len(unique_contrast)):
        pcontrast[i] = np.sum(p[sorted_indices[indices[i]:indices[i+1]]])
    
    contrast_energy = np.sum(unique_contrast**2 * pcontrast)
    contrast_inverse_moment = np.sum((1/(1+unique_contrast**2)) * pcontrast)
    contrast_ave = np.sum(unique_contrast * pcontrast)
    contrast_var = np.sum((unique_contrast - contrast_ave)**2 * pcontrast)
    contrast_entropy = -np.sum(pcontrast * np.log(pcontrast + 1e-10))
    
    # Calculate Intensity Features
    all_intensity = (pi + pj) / 2
    sorted_indices = np.argsort(all_intensity)
    sorted_intensity = all_intensity[sorted_indices]
    
    # Find unique intensity values and accumulate probabilities
    unique_intensity, indices = np.unique(sorted_intensity, return_index=True)
    indices = np.append(indices, len(sorted_intensity))
    
    pintensity = np.zeros(len(unique_intensity))
    for i in range(len(unique_intensity)):
        pintensity[i] = np.sum(p[sorted_indices[indices[i]:indices[i+1]]])
    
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
        correlation = np.nan
    else:
        correlation = np.sum((pi - mu_x) * (pj - mu_y) * p) / (sigma_x * sigma_y)
    
    # Calculate Information Features
    px_grid, py_grid = np.meshgrid(px, py)
    log_px_grid, log_py_grid = np.meshgrid(np.log(px + 1e-10), np.log(py + 1e-10))
    
    h1 = -np.sum(p * np.log(px_all[pj.astype(int)] * py_all[pi.astype(int)] + 1e-10))
    h2 = -np.sum(px_grid.flatten() * py_grid.flatten() * (log_px_grid.flatten() + log_py_grid.flatten()))
    hx = -np.sum(px * np.log(px + 1e-10))
    hy = -np.sum(py * np.log(py + 1e-10))
    
    information_measure1 = (entropy - h1) / max(hx, hy)
    information_measure2 = np.sqrt(1 - np.exp(-2 * (h2 - entropy)))
    
    # Store all feature values
    feats['val'] = np.array([
        contrast_energy, contrast_inverse_moment,
        contrast_ave, contrast_var, contrast_entropy,
        intensity_ave, intensity_variance, intensity_entropy,
        entropy, energy,
        correlation,
        information_measure1, information_measure2
    ])
    
    return feats
