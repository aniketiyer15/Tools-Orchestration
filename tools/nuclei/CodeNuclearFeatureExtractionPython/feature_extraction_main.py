import os
import numpy as np
from skimage import io
from extract_all_features_V2 import extract_all_features_V2

def feature_extraction_main(wsi_id=1):
    """
    Main function to extract features from tissue images.
    
    Parameters:
    wsi_id : int
        ID of the WSI to process
    """
    # Convert string input to integer if needed
    if isinstance(wsi_id, str):
        wsi_id = int(wsi_id)
    
    # Set parameters
    alpha = 0.5  # UH parameter
    r = 0.15     # UH parameter
    imgSize = 2000
    
    # Define paths
    savepath = '/scratch/users/user/UH/nuclei_feats/'
    WSI_tiles_path = '/scratch/users/user/UH/uh_tiles/uh_2nd/'
    WSI_NucleiSeg_path = '/scratch/users/user/UH/tumor_nulei_segm'
    
    # Create save directory if it doesn't exist
    os.makedirs(savepath, exist_ok=True)
    
    # Get list of WSI files
    WSI_files = os.listdir(WSI_tiles_path)
    
    # Process the specified WSI
    k = wsi_id + 2  # Adjust index (2 is added in the original code)
    
    if k < len(WSI_files):
        each_WSI_name = WSI_files[k]
        WSI_tiles_path_full = os.path.join(WSI_tiles_path, each_WSI_name)
        nucleiSegs_of_a_WSI_path = os.path.join(WSI_NucleiSeg_path, each_WSI_name)
        
        # Get list of tiles for this WSI
        Tiles_of_a_WSI = os.listdir(WSI_tiles_path_full)
        
        # Initialize lists to store results
        all_tiles_feats_of_WSI_ep = []
        skip_wsi = {'index': [], 'tiles': []}
        
        # Process each tile
        for kk in range(3, len(Tiles_of_a_WSI)):
            tile_id = kk - 2
            print(f"Processing WSI {wsi_id}, Tile {tile_id}")
            
            # Load the tile image
            tile_path = os.path.join(WSI_tiles_path_full, Tiles_of_a_WSI[kk])
            I = io.imread(tile_path)
            
            # Check if image should be skipped
            if np.mean(np.mean(rgb2gray(I))) > 220 or I.shape[0] != imgSize or I.shape[1] != imgSize:
                skip_wsi['index'] = wsi_id
                skip_wsi['tiles'].append(tile_id)
                continue
            
            # Load nuclei mask
            nuclei_mask_path = os.path.join(nucleiSegs_of_a_WSI_path, Tiles_of_a_WSI[kk])
            nuclei_mask = rgb2gray(io.imread(nuclei_mask_path))
            
            # Process nuclei mask
            ns = measure.regionprops(nuclei_mask)
            
            # Split touching nuclei by image opening
            afterOpening = np.zeros_like(nuclei_mask)
            try:
                # Find label 255 regions
                index_255 = next(i for i, prop in enumerate(ns) if prop.label == 255)
                coords = ns[index_255].coords
                
                for coord in coords:
                    afterOpening[coord[0], coord[1]] = 255
                    
                # Apply opening operation
                from skimage import morphology
                se = morphology.disk(3)
                mask = morphology.opening(afterOpening, se)
            except:
                # If no label 255, use the original mask
                mask = nuclei_mask > 0
            
            # Extract features
            each_tile_feats_of_WSI = []
            each_tile_description_of_WSI = {}
            
            for descriptor in range(1, 6):
                try:
                    feats, description = extract_all_features_V2(mask, I, alpha, r, descriptor)
                    each_tile_feats_of_WSI.extend(feats[descriptor])
                    each_tile_description_of_WSI[descriptor] = description
                except Exception as e:
                    print(f"Error extracting features for descriptor {descriptor}: {e}")
                    # Add placeholder features
                    if descriptor == 1:  # Graph features
                        each_tile_feats_of_WSI.extend(np.zeros(51))
                    elif descriptor == 2:  # Morph features
                        each_tile_feats_of_WSI.extend(np.zeros(40))
                    elif descriptor == 3:  # CGT features
                        each_tile_feats_of_WSI.extend(np.zeros(39))
                    elif descriptor == 4:  # CCG features
                        each_tile_feats_of_WSI.extend(np.zeros(26))
                    elif descriptor == 5:  # Texture features
                        each_tile_feats_of_WSI.extend(np.zeros(26))
            
            # Add to all tiles
            all_tiles_feats_of_WSI_ep.append(each_tile_feats_of_WSI)
        
        # Save results
        np.savez(
            os.path.join(savepath, f"{each_WSI_name}.npz"),
            all_tiles_feats_of_WSI_ep=all_tiles_feats_of_WSI_ep,
            each_tile_description_of_WSI=each_tile_description_of_WSI,
            skip_wsi=skip_wsi
        )
        
        print(f"Saved features for WSI {each_WSI_name}")
    else:
        print(f"WSI ID {wsi_id} out of range")

# Helper functions
def rgb2gray(rgb):
    """Convert RGB to grayscale"""
    return np.dot(rgb[...,:3], [0.2989, 0.5870, 0.1140])

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        feature_extraction_main(sys.argv[1])
    else:
        feature_extraction_main()
