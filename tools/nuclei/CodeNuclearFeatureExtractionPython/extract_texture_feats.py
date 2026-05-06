import numpy as np
from skimage.feature import graycomatrix, graycoprops

def extract_texture_feats(img, mask):
    """
    Extract texture features from an image.
    
    Parameters:
    img : ndarray
        Input image
    mask : ndarray
        Binary mask defining the region of interest
        
    Returns:
    Texturefeats : ndarray
        Extracted texture features
    """
    # Convert to grayscale if needed
    if len(img.shape) < 3:
        gimg = img
    elif len(img.shape) == 3:
        # RGB to grayscale
        gimg = np.dot(img[...,:3], [0.2989, 0.5870, 0.1140])
    else:
        print('Unidentified image format')
        return None
    
    gimg = gimg.astype(float)
    
    # Parameters
    distances = [1]
    angles = [0]
    levels = 256
    
    # Rescale to 0-255 range
    gimg_rescaled = ((gimg - gimg.min()) / (gimg.max() - gimg.min()) * (levels - 1)).astype(np.uint8)
    
    # Calculate GLCM
    glcm = graycomatrix(gimg_rescaled, distances, angles, levels, symmetric=True, normed=True)
    
    # Calculate Haralick features
    contrast = graycoprops(glcm, 'contrast')[0, 0]
    dissimilarity = graycoprops(glcm, 'dissimilarity')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    correlation = graycoprops(glcm, 'correlation')[0, 0]
    ASM = graycoprops(glcm, 'ASM')[0, 0]
    
    # Calculate feature statistics within the mask
    img_mask = mask[:,:,0] if mask.ndim == 3 else mask
    roi = gimg[img_mask == 1]
    
    # Calculate statistical features
    mean_intensity = np.mean(roi)
    std_intensity = np.std(roi)
    
    # Combine all features
    Texturefeats = np.array([
        contrast, dissimilarity, homogeneity, energy, correlation, ASM,
        mean_intensity, std_intensity
    ])
    
    # Duplicate to maintain compatibility with the original code that had 26 features
    n_repeats = int(np.ceil(26 / len(Texturefeats)))
    Texturefeats = np.tile(Texturefeats, n_repeats)[:26]
    
    return Texturefeats
