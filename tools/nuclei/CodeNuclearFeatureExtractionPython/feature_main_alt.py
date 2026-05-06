import os
import numpy as np
from skimage import io
from extract_all_features_V2 import extract_all_features_V2
import matplotlib.pyplot as plt

def feature_main_alt(wsi_ind=None):
    """
    Main function to extract features from tissue images.
    
    Parameters:
    wsi_ind : int, optional
        Index of the WSI to process
    """
    # Set parameters
    alpha = 0.45
    r = 0.21
    
    # Define paths
    savepath = 'H:/Yuli/feature_extraction_hj/feature_extraction_result'
    WSI_tiles_path = 'W:/scratch/users/user/tumor_tiles/'
    WSI_NucleiSeg_path = 'W:/scratch/users/user/tumor_nulei_seg/'
    
    # Create save directory if it doesn't exist
    os.makedirs(savepath, exist_ok=True)
    
    # Get list of WSI files
    WSI_files = os.listdir(WSI_tiles_path)
    
    all_WSI_all_tiles_features = {}
    
    # Process one or all WSIs
    for k in range(3, 4):  # Modify range for processing multiple WSIs
        wsi_ind = k - 2
        
        each_WSI_name = WSI_files[k]
        WSI_tiles_path_full = os.path.join(WSI_tiles_path, each_WSI_name)
        nucleiSegs_of_a_WSI_path = os.path.join(WSI_NucleiSeg_path, each_WSI_name)
        
        # Get list of tiles for this WSI
        Tiles_of_a_WSI = os.listdir(WSI_tiles_path_full)
        
        all_tiles_feats_of_a_WSI = []
        
        # Process each tile
        for kk in range(3, 4):  # Modify range for processing multiple tiles
            tile_id = kk - 2
            
            # Load the tile image
            I = io.imread(os.path.join(WSI_tiles_path_full, Tiles_of_a_WSI[kk]))
            
            # Load and process nuclei mask
            mask = io.imread(os.path.join(nucleiSegs_of_a_WSI_path, Tiles_of_a_WSI[kk]))
            
            # Apply nuclei declumping (placeholder - replace with actual implementation)
            mask = nuclei_declump_main(mask)
            
            # Extract features
            each_tile_feats_of_a_WSI = []
            each_tile_description_of_a_WSI = {}
            
            # Only extracting morph features (descriptor=2)
            descriptor = 2
            feats, description = extract_all_features_V2(mask, I, alpha, r, descriptor)
            each_tile_feats_of_a_WSI.extend(feats[descriptor])
            each_tile_description_of_a_WSI[descriptor] = description
            
            # Add to all tiles
            all_tiles_feats_of_a_WSI.append(each_tile_feats_of_a_WSI)
        
        # Store features for this WSI
        all_WSI_all_tiles_features[wsi_ind] = all_tiles_feats_of_a_WSI
        
        # Save individual WSI features
        np.save(os.path.join(savepath, f"{each_WSI_name}_WSI_feats.npy"), {
            'all_tiles_feats_of_a_WSI': all_tiles_feats_of_a_WSI,
            'each_tile_description_of_a_WSI': each_tile_description_of_a_WSI
        })
    
    # Save all WSI features
    np.save(os.path.join(savepath, 'all_WSI_feats.npy'), all_WSI_all_tiles_features)

# Placeholder for nuclei declumping function
def nuclei_declump_main(mask):
    """
    Process nuclei mask to split touching nuclei.
    
    Parameters:
    mask : ndarray
        Input nuclei mask
        
    Returns:
    processed_mask : ndarray
        Processed mask with separated nuclei
    """
    # This is a placeholder - replace with actual implementation
    # Simple implementation: apply watershed to separate touching nuclei
    from skimage import morphology
    from skimage.segmentation import watershed
    from scipy import ndimage
    
    # Ensure mask is binary
    binary_mask = mask > 0
    
    # Calculate distance transform
    distance = ndimage.distance_transform_edt(binary_mask)
    
    # Find local maxima to use as markers
    local_max = morphology.local_maxima(distance)
    markers = ndimage.label(local_max)[0]
    
    # Apply watershed
    labels = watershed(-distance, markers, mask=binary_mask)
    
    return labels

if __name__ == "__main__":
    feature_main_alt()
