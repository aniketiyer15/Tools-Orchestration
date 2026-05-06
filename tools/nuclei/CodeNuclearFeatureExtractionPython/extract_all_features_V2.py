import numpy as np
import json
import os
from DLMask2bounds_function_noorginput import DLMask2bounds_function_noorginput
from get_graph_features import get_graph_features
from morph_features import morph_features
from extract_CGT_features_v3 import extract_CGT_features_v2
from construct_ccgs_optimized import construct_ccgs_optimized
from cluster_graph_features_optimized import cluster_graph_features
from cellvec2array import cellvec2array
import haralick_img_nuclei_wise
import haralick_img_nuclei_wise_yl

def extract_all_features_V2(mask, img, alpha, r, descriptor):
    """
    Extract nuclei features including global graph, shape, cell cluster graph,
    cell orientation entropy, and haralick features.
    
    Parameters:
    mask : ndarray
        Binary mask image
    img : ndarray
        Original image
    alpha : float
        Alpha parameter for CCG construction
    r : float
        Radius parameter for CCG construction
    descriptor : int
        Feature type to extract (1-5)
        
    Returns:
    feats : dict
        Dictionary of extracted features
    description : list
        List of feature descriptions
    """
    # Load feature descriptions
    with open('NewImgDescription2.json', 'r') as f:
        o = json.load(f)
    
    bounds = DLMask2bounds_function_noorginput(mask)
    
    feats = {}
    description = {}
    
    if descriptor == 1:
        print('\nExtracting Graph Features...')
        feats[1] = extract_graph_feats(bounds, mask)
        
        with open('GraphFeatureDescription.json', 'r') as f:
            graph_desc = json.load(f)
        description[1] = graph_desc['Description']['ImageFeatures'][:51]
    
    elif descriptor == 2:
        print('\nExtracting Morph Features...')
        feats[2] = extract_morph_feats(bounds)
        temp = [i for i, s in enumerate(o['Description']['ImageFeatures']) if 'Shape' in s]
        description[2] = [o['Description']['ImageFeatures'][i] for i in temp]
    
    elif descriptor == 3:
        print('\nExtracting CGT Features...')
        feats[3] = extract_CGT_feats(bounds, alpha, r)
        
        temp = [i for i, s in enumerate(o['Description']['ImageFeatures']) if 'CORE' in s]
        description[3] = [o['Description']['ImageFeatures'][i] for i in temp]
    
    elif descriptor == 4:
        print('\nExtracting CCG Features...')
        tempclusterfeats, _ = extract_cluster_graph_feats(bounds, alpha, r)
        tempclusterfeats = cellvec2array(tempclusterfeats)
        feats[4] = tempclusterfeats
        
        temp = [i for i, s in enumerate(o['Description']['ImageFeatures']) if 'CCG' in s]
        description[4] = [o['Description']['ImageFeatures'][i] for i in temp]
    
    elif descriptor == 5:
        print('\nExtracting texture Features...')
        feats[5] = extract_texture_feats(img, mask)
        
        temp = [i for i, s in enumerate(o['Description']['ImageFeatures']) if 'Haralick' in s]
        description[5] = [o['Description']['ImageFeatures'][i] for i in temp]
    
    # Combine descriptions
    desc_list = description.get(descriptor, [])
    for i in range(len(desc_list)):
        desc_list[i] = f"{desc_list[i]}_{descriptor}"
    
    return feats, desc_list

def extract_graph_feats(bounds, mask):
    """Extract graph features from bounds."""
    gb_r = np.array([b['centroid_r'] for b in bounds])
    gb_c = np.array([b['centroid_c'] for b in bounds])
    
    if len(bounds) >= 3:  # Delaunay triangle requires at least 3 points
        graphfeats = get_graph_features(gb_r.reshape(-1, 1), gb_c.reshape(-1, 1))
    else:
        graphfeats = np.full(51, np.nan)
    
    return graphfeats

def extract_morph_feats(bounds):
    """Extract morphological features from bounds."""
    gb_r = [b['r'] for b in bounds]
    gb_c = [b['c'] for b in bounds]
    
    feats = []
    badglands = []
    
    for j in range(len(gb_r)):
        try:
            feat = morph_features(np.array(gb_r[j]), np.array(gb_c[j]))
            feats.append(feat)
        except Exception as e:
            badglands.append(j)
    
    if len(feats) > 0:
        feats = np.array(feats)
        
        # Check for NaN values
        for k1 in range(feats.shape[0]):
            if np.any(np.isnan(feats[k1, :])):
                badglands.append(k1)
        
        # Remove duplicates and out of range indices
        badglands = list(set(badglands))
        badglands = [bg for bg in badglands if bg < feats.shape[0]]
        
        # Set bad glands to 0
        feats[badglands, :] = 0
        
        # Calculate statistics on features
        morphfeats = np.concatenate([
            np.mean(feats, axis=0),
            np.std(feats, axis=0),
            np.median(feats, axis=0),
            np.min(feats, axis=0) / np.maximum(np.max(feats, axis=0), 1e-10)
        ])
    else:
        # Return NaN if no valid features
        morphfeats = np.full(40, np.nan)  # Assuming 10 features * 4 statistics
    
    return morphfeats

def extract_CGT_feats(bounds, alpha, r):
    """Extract CGT features from bounds."""
    if len(bounds) >= 3:
        CGTfeats, c_matrix, info, feats, network, edges = extract_CGT_features_v2(bounds, alpha, r)
    else:
        CGTfeats = np.full(39, np.nan)
    
    return CGTfeats

def extract_cluster_graph_feats(bounds, alpha, r):
    """Extract cluster graph features from bounds."""
    VX, VY, x, y, edges = construct_ccgs_optimized(bounds, alpha, r)
    
    if len(bounds) >= 3:
        CCGfeats, feature_list = cluster_graph_features(bounds, edges)
    else:
        CCGfeats = np.full(26, np.nan)
        feature_list = []
    
    return CCGfeats, feature_list

def extract_texture_feats(img, mask):
    """Extract texture features from the image."""
    # Ensure image is grayscale
    if len(img.shape) < 3:
        gimg = img
    elif len(img.shape) == 3:
        # Convert to grayscale if RGB
        gimg = np.dot(img[...,:3], [0.2989, 0.5870, 0.1140])
    else:
        print('Unidentified image format')
        return np.full(26, np.nan)
    
    gimg = gimg.astype(float)
    
    # Process based on mask type
    if len(np.unique(mask)) > 2:  # Labeled mask
        f = haralick_img_nuclei_wise_yl.haralick_img_nuclei_wise_yl(gimg, mask, 8)
    else:  # Binary mask
        f = haralick_img_nuclei_wise.haralick_img_nuclei_wise(gimg, mask, 8)
    
    Hf = f['img3']
    Texturefeats = np.zeros(2 * Hf.shape[1])
    
    for n in range(Hf.shape[1]):
        Texturefeats[2*n] = np.mean(Hf[:, n])
        Texturefeats[2*n+1] = np.std(Hf[:, n])
    
    return Texturefeats
