import os
import numpy as np
from skimage import io
from openslide import OpenSlide
import pandas as pd
from tqdm import tqdm

def extractTILFeatsTCGA(imgFolder, imgExt, featFolder, lympModel, tileSize, quality, startInd, endInd):
    """
    Extracts TIL-related features for every TCGA image tile.
    
    Parameters:
    imgFolder : str
        Path to folder with original images
    imgExt : str
        Image extension
    featFolder : str
        Path to save features
    lympModel : object
        Trained lymphocyte classifier model
    tileSize : int
        Size of image tiles
    quality : dict
        Quality thresholds
    startInd, endInd : int
        Start and end indices for processing
        
    Returns:
    feats : list
        Types of features extracted
    numGroups : list
        Number of groups for each feature type
    """
    saturationLimit = quality['saturation']
    redChannelLimit = quality['red']
    
    # Load target image for normalization
    TargetImage = io.imread('/home/user/243_29_32.png')
    
    # Set folders
    nucSegFolder = os.path.join(featFolder, 'masks/nuc_seg/')
    outputFolder = os.path.join(featFolder, 'features/TIL_detection/')
    
    # Create output folder if it doesn't exist
    os.makedirs(outputFolder, exist_ok=True)
    
    # Get list of images
    imgList = os.listdir(nucSegFolder)
    numImgs = len(imgList)
    
    # Process each image
    for i in range(startInd, min(endInd, numImgs)):
        print(f'>>>>> Processing image {i}: {imgList[i]}')
        
        # Create output directory for this image
        img_output_dir = os.path.join(outputFolder, imgList[i])
        os.makedirs(img_output_dir, exist_ok=True)
        
        # Get list of files for this image
        files = [f for f in os.listdir(os.path.join(nucSegFolder, imgList[i])) if f.endswith('.png')]
        numFiles = len(files)
        print(numFiles)
        
        # Open the slide
        slide = OpenSlide(os.path.join(imgFolder, imgList[i] + imgExt))
        
        # Process each tile
        for j in range(numFiles):
            # Check if feature file already exists
            fileName = os.path.join(nucSegFolder, imgList[i], files[j])
            baseFileName = os.path.splitext(files[j])[0]
            lympFile = os.path.join(img_output_dir, f'{baseFileName}.npz')
            
            if not os.path.exists(lympFile):
                # Load nuclei mask
                M = io.imread(fileName)
                
                # Extract coordinates from filename
                pos = os.path.basename(fileName).replace(imgList[i], '').split('_')
                r = int(pos[2][1:])  # Remove 'r' prefix
                c = int(pos[3][1:].replace('.png', ''))  # Remove 'c' prefix and '.png'
                
                print(f"Reading region at {r}, {c} from {os.path.join(imgFolder, imgList[i] + imgExt)}")
                
                # Read the tile from the slide
                I = np.array(slide.read_region((c, r), 0, (tileSize, tileSize)))
                I = I[:, :, 1:4]  # Remove alpha channel
                
                # Check quality criteria
                if getSaturationPercentage(I) > saturationLimit and getRedMetric(I) > redChannelLimit:
                    # Normalize the image (to be implemented)
                    I_normalized = normalize_staining(I, TargetImage)
                    
                    # Extract nuclei features (to be implemented)
                    nucCentroids, imgProps, nucFeatures = getNucLocalFeatures(I_normalized, M)
                    
                    # Predict lymphocytes
                    _, prob_lym = lympModel.predict(nucFeatures[:, :7])
                    
                    # Post-processing
                    aUT = 400  # Area upper threshold
                    aLT = 150  # Area lower threshold
                    iUT = 250  # Intensity upper threshold
                    iLT = 30   # Intensity lower threshold
                    thresh = 1.9  # Classification threshold
                    
                    # Convert to grayscale for intensity measurement
                    J = np.mean(I_normalized, axis=2).astype(np.uint8)
                    
                    # Calculate intensity and area for each nucleus
                    intensity = np.array([np.mean(J.flat[props.coords[:, 0] * J.shape[1] + props.coords[:, 1]]) 
                                       for props in imgProps])
                    area = np.array([props.area for props in imgProps])
                    
                    # Classify lymphocytes
                    isLymphocyte = (prob_lym[:, 0] > thresh) & (area < aUT) & (area > aLT) & (intensity < iUT) & (intensity > iLT)
                    
                    # Extract density feature
                    DensFeat = np.sum(isLymphocyte) / len(isLymphocyte) if len(isLymphocyte) > 0 else 0
                    
                    # Extract spatial features (to be implemented)
                    DentilFeat = getDenTILFeatures(I_normalized, 
                                                  nucCentroids[isLymphocyte], 
                                                  nucCentroids[~isLymphocyte], 
                                                  nucFeatures[isLymphocyte, 0])
                    
                    # Group coordinates by lymphocyte status
                    coords_2gr = [nucCentroids[isLymphocyte], nucCentroids[~isLymphocyte]]
                    
                    # Extract spatial TIL features with different parameters
                    Spatil2Feat_2gr_37, featNames_2gr = getSpaTILFeatures_v2(coords_2gr, 5, 0.37)
                    Spatil2Feat_2gr_40 = getSpaTILFeatures_v2(coords_2gr, 5, 0.40)
                    Spatil2Feat_2gr_43 = getSpaTILFeatures_v2(coords_2gr, 5, 0.43)
                    
                    # Save features
                    np.savez(lympFile, 
                            nucCentroids=nucCentroids,
                            nucFeatures=nucFeatures,
                            isLymphocyte=isLymphocyte,
                            Spatil2Feat_2gr_37=Spatil2Feat_2gr_37,
                            Spatil2Feat_2gr_40=Spatil2Feat_2gr_40,
                            Spatil2Feat_2gr_43=Spatil2Feat_2gr_43,
                            DensFeat=DensFeat,
                            DentilFeat=DentilFeat,
                            featNames_2gr=featNames_2gr)
                    
                    print(f"Saved: {lympFile}")
                    print("Next patch:")
        
        # Close the slide
        slide.close()
    
    # Define feature types and groups
    feats = ['Spatil2Feat_2gr_37', 'Spatil2Feat_2gr_40', 'Spatil2Feat_2gr_43',
            'DentilFeat', 'DensFeat']
    numGroups = [2, 2, 2, 2, 1]
    
    print('\n\n<<<< Processing Done!!! >>>>\n\n')
    
    return feats, numGroups

# Helper functions (to be implemented based on your requirements)
def getSaturationPercentage(image):
    """Calculate the percentage of saturated pixels in an image."""
    # Convert RGB to HSV
    hsv = rgb_to_hsv(image)
    # Extract saturation channel
    S = hsv[:, :, 1]
    # Calculate percentage of pixels with saturation > 0.5
    return np.mean(S > 0.5) * 100

def getRedMetric(image):
    """Calculate a metric based on the red channel."""
    # Extract red channel
    R = image[:, :, 0]
    # Calculate mean red value
    return np.mean(R)

def normalize_staining(image, target):
    """Normalize staining of an image to match target image."""
    # Simple implementation - actual implementation would use Macenko method
    # This is a placeholder
    return image

def getNucLocalFeatures(image, mask):
    """Extract features for each nucleus in the mask."""
    # Get nuclei properties
    from skimage import measure
    labeled_mask = measure.label(mask)
    props = measure.regionprops(labeled_mask, intensity_image=image)
    
    # Extract centroids and areas
    centroids = np.array([prop.centroid for prop in props])
    
    # Create dummy features (7 features per nucleus)
    features = np.zeros((len(props), 7))
    for i, prop in enumerate(props):
        features[i, 0] = prop.area
        features[i, 1] = prop.perimeter
        features[i, 2] = prop.eccentricity
        features[i, 3] = prop.mean_intensity
        features[i, 4] = prop.solidity
        features[i, 5] = prop.extent
        features[i, 6] = prop.orientation
    
    return centroids, props, features

def getDenTILFeatures(image, lym_centroids, non_lym_centroids, lym_areas):
    """Extract density-based TIL features."""
    # Placeholder - return dummy features
    return np.array([len(lym_centroids), np.mean(lym_areas) if len(lym_areas) > 0 else 0])

def getSpaTILFeatures_v2(coords_groups, k, alpha):
    """Extract spatial TIL features."""
    # Placeholder - return dummy features and names
    featNames = [f'Feature_{i}' for i in range(20)]
    features = np.random.rand(20)
    return features, featNames

def rgb_to_hsv(rgb):
    """Convert RGB image to HSV color space."""
    # Implementation based on RGB to HSV conversion
    r, g, b = rgb[:, :, 0] / 255.0, rgb[:, :, 1] / 255.0, rgb[:, :, 2] / 255.0
    
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    v = maxc
    
    deltac = maxc - minc
    s = np.zeros_like(v)
    mask = maxc != 0
    s[mask] = deltac[mask] / maxc[mask]
    
    h = np.zeros_like(v)
    mask = deltac != 0
    
    rc = np.zeros_like(v)
    mask_r = mask & (maxc == r)
    rc[mask_r] = (g[mask_r] - b[mask_r]) / deltac[mask_r]
    
    gc = np.zeros_like(v)
    mask_g = mask & (maxc == g)
    gc[mask_g] = 2.0 + (b[mask_g] - r[mask_g]) / deltac[mask_g]
    
    bc = np.zeros_like(v)
    mask_b = mask & (maxc == b)
    bc[mask_b] = 4.0 + (r[mask_b] - g[mask_b]) / deltac[mask_b]
    
    h = (rc + gc + bc) / 6.0
    h[h < 0] += 1.0
    
    return np.stack([h, s, v], axis=2)
