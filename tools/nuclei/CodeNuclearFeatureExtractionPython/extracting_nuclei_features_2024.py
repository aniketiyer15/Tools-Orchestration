import os
import sys
import numpy as np
import pandas as pd
from skimage import io
import cv2

from extract_all_features_V2 import extract_all_features_V2

def extracting_nuclei_features_single():
    """
    Extract nuclei features from a single image and print a dictionary of column-value pairs.
    The first command-line argument is taken as the input RGB image.
    The nuclei mask is fixed at "./masks/nuclei_mask.png".
    """
    # Ensure we received an input image path from command-line arguments
    if len(sys.argv) < 2:
        print("Usage: python script.py <path_to_rgb_image>")
        sys.exit(1)
        
    # Get the input image path from the first argument
    colorImagePath = sys.argv[1]
    # Derive mask path from image path
    # HoverNet creates cell_masks/ alongside images/ in the patient ROI dir
    img_path = os.path.abspath(colorImagePath)
    img_name = os.path.basename(img_path)
    roi_dir = os.path.dirname(os.path.dirname(img_path))  # up from images/
    nucleiMaskPath = os.path.join(roi_dir, 'cell_masks', img_name)
    if not os.path.exists(nucleiMaskPath):
        # Fallback: try masks/ in cwd
        nucleiMaskPath = os.path.join('masks', 'nuclei_mask.png')
    if not os.path.exists(nucleiMaskPath):
        print(f'Warning: No mask found for {img_name}, skipping')
        sys.exit(0)
    
    # Load feature descriptions (headers) from the provided NPZ file
    npz_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'all_WSI_all_tiles_features.npz')
    all_features_loaded = np.load(npz_path, allow_pickle=True)
    graphheader   = all_features_loaded['each_WSI_each_tile_descript'][0]
    morphheader   = all_features_loaded['each_WSI_each_tile_descript'][1]
    COREheader    = all_features_loaded['each_WSI_each_tile_descript'][2]
    CCGheader     = all_features_loaded['each_WSI_each_tile_descript'][3]
    haralickheader= all_features_loaded['each_WSI_each_tile_descript'][4]
    
    # Helper to shorten header names to a maximum of 63 characters
    shortenHeader = lambda x: x[:min(63, len(x))]
    
    shortGraphHeader   = [shortenHeader(h) for h in graphheader]
    shortMorphHeader   = [shortenHeader(h) for h in morphheader]
    shortCOREHeader    = [shortenHeader(h) for h in COREheader]
    shortCCGHeader     = [shortenHeader(h) for h in CCGheader]
    shortHaralickHeader= [shortenHeader(h) for h in haralickheader]
    
    # Load the images
    original_image = io.imread(colorImagePath)
    nuclei_mask    = io.imread(nucleiMaskPath)
    
    # Resize the original image to match the mask size (using mask width)
    size_nm = nuclei_mask.shape[1]
    original_image_resized = resize_image(original_image, (size_nm, size_nm))
    # Convert nuclei mask to binary (assume values > 0.1 indicate nuclei)
    nuclei_mask_bw = nuclei_mask > 0.1
    
    if not np.any(nuclei_mask_bw):
        print('nuclei mask is empty')
        sys.exit(1)
    
    try:
        # Extract features using the different pipeline types
        graph_feats   = extract_all_features_V2(nuclei_mask_bw, original_image_resized, 0.37, 0.14, 1)
        morph_feats   = extract_all_features_V2(nuclei_mask_bw, original_image_resized, 0.37, 0.14, 2)
        core_feats    = extract_all_features_V2(nuclei_mask_bw, original_image_resized, 0.37, 0.14, 3)
        ccg_feats     = extract_all_features_V2(nuclei_mask_bw, original_image_resized, 0.37, 0.14, 4)
        haralik_feats = extract_all_features_V2(nuclei_mask_bw, original_image_resized, 0.37, 0.14, 5)
        
        # Adjust headers and pad data if needed
        morph_feats_adjusted, shortMorphHeader_adjusted = adjustHeadersAndPadData(morph_feats[2], shortMorphHeader)
        graph_feats_adjusted, shortGraphHeader_adjusted = adjustHeadersAndPadData(graph_feats[1], shortGraphHeader)
        core_feats_adjusted,  shortCOREHeader_adjusted   = adjustHeadersAndPadData(core_feats[3], shortCOREHeader)
        ccg_feats_adjusted,   shortCCGHeader_adjusted    = adjustHeadersAndPadData(ccg_feats[4], shortCCGHeader)
        haralik_feats_adjusted, shortHaralickHeader_adjusted = adjustHeadersAndPadData(haralik_feats[5], shortHaralickHeader)
        
        # Create DataFrames for each feature set
        graphDF   = pd.DataFrame([graph_feats_adjusted], columns=shortGraphHeader_adjusted)
        morphDF   = pd.DataFrame([morph_feats_adjusted], columns=shortMorphHeader_adjusted)
        coreDF    = pd.DataFrame([core_feats_adjusted], columns=shortCOREHeader_adjusted)
        ccgDF     = pd.DataFrame([ccg_feats_adjusted], columns=shortCCGHeader_adjusted)
        haralickDF= pd.DataFrame([haralik_feats_adjusted], columns=shortHaralickHeader_adjusted)
        
        # Combine all feature DataFrames side-by-side
        combinedDF = pd.concat([graphDF, morphDF, coreDF, ccgDF, haralickDF], axis=1)
        # Add the filename column
        combinedDF['filename'] = os.path.basename(colorImagePath)
        
        # Convert the combined DataFrame row to a dictionary
        result_dict = combinedDF.to_dict('records')[0]
        print("Extracted Feature Dictionary:")
        print(result_dict)
        
    except Exception as e:
        print(f"Error processing image: {e}")

def adjustHeadersAndPadData(data, header):
    """
    Adjust headers and pad data if needed.
    
    Parameters:
        data : ndarray or list
            Feature data.
        header : list
            Feature headers.
        
    Returns:
        adjustedData : ndarray
            Adjusted feature data.
        adjustedHeader : list
            Adjusted feature headers.
    """
    if isinstance(data, list):
        data = np.array(data)
    
    if data.ndim > 1:
        numColumns = data.shape[1]
    else:
        numColumns = len(data)
    
    numHeaders = len(header)
    
    if numColumns > numHeaders:
        adjustedHeader = header + [f'Var{x}' for x in range(numHeaders+1, numColumns+1)]
        adjustedData = data
    elif numColumns < numHeaders:
        adjustedHeader = header
        if data.ndim > 1:
            adjustedData = np.hstack([data, np.zeros((data.shape[0], numHeaders - numColumns))])
        else:
            adjustedData = np.hstack([data, np.zeros(numHeaders - numColumns)])
    else:
        adjustedHeader = header
        adjustedData = data
    
    return adjustedData, adjustedHeader

def resize_image(image, size):
    """Resize image to target size."""
    from skimage.transform import resize
    return resize(image, size, preserve_range=True).astype(image.dtype)

def clean_column_name(col):
    """Clean and standardize column names."""
    import re
    return re.sub(r'[^a-zA-Z0-9_]', '_', str(col))

if __name__ == "__main__":
    extracting_nuclei_features_single()
