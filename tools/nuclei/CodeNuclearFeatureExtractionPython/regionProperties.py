import numpy as np
from skimage import measure
from scipy import ndimage
import networkx as nx

def regionProperties(I, L):
    """
    Calculate region properties for labeled regions in an image.
    
    Parameters:
    I : ndarray
        Input image
    L : ndarray
        Label matrix
        
    Returns:
    P : list of dict
        List of region property dictionaries
    """
    PADDING = 1.5
    
    # Get basic region properties
    # Note: the image is inverted
    props = measure.regionprops(L, 255-I)
    
    # Extract separate images and label images (masks) for each region
    R, M, D = labelmatrixToROI(255-I, L, PADDING, None, props)
    
    # Calculate additional properties for each region
    for k in range(len(props)):
        c = props[k].centroid
        w = props[k].weighted_centroid
        d = props[k].equivalent_diameter
        a = props[k].area
        l = props[k].perimeter
        
        region = R[k]
        regionMask = M[k]
        distance = D[k]
        
        # Get pixel values within the region
        pixelValues = region[regionMask]
        
        # Circularity
        circularity = 4 * np.pi * a / l**2
        
        # Elliptical deviation
        # Difference between the region and elliptical approximation
        ellipse = distance <= 1
        intersection = ellipse & regionMask
        ellipticalDeviation = 1 - 2 * np.sum(intersection) / (props[k].area + np.sum(ellipse))
        
        # Mass displacement
        # Distance between centroid and weighted centroid normalized with equivalent diameter
        massDisplacement = np.sqrt(np.sum((np.array(c) - np.array(w))**2)) / d
        
        # Integrated intensity
        integratedIntensity = np.sum(pixelValues)
        
        # Mean intensity
        meanIntensity = np.mean(pixelValues)
        
        # Intensity deviation
        intensityDeviation = np.std(pixelValues)
        
        # Intensity range
        intensityRange = np.percentile(pixelValues, 97.5) - np.percentile(pixelValues, 2.5)
        
        # Define the inside and outside boundaries
        se = ndimage.generate_binary_structure(2, 1)
        se = ndimage.iterate_structure(se, int(round(d/8)))
        insideBoundary = np.logical_xor(regionMask, ndimage.binary_erosion(regionMask, se))
        outsideBoundary = np.logical_xor(regionMask, ndimage.binary_dilation(regionMask, se))
        
        # Get pixel values at boundaries
        insideBoundaryValues = region[insideBoundary]
        outsideBoundaryValues = region[outsideBoundary]
        
        # Inside boundary intensity statistics
        meanInsideBoundaryIntensity = np.mean(insideBoundaryValues)
        insideBoundaryIntensityDeviation = np.std(insideBoundaryValues)
        insideBoundaryIntensityRange = (np.percentile(insideBoundaryValues, 97.5) - 
                                         np.percentile(insideBoundaryValues, 2.5))
        normalizedInsideBoundaryIntensity = meanInsideBoundaryIntensity / meanIntensity
        
        # Outside boundary intensity statistics
        meanOutsideBoundaryIntensity = np.mean(outsideBoundaryValues)
        outsideBoundaryIntensityDeviation = np.std(outsideBoundaryValues)
        outsideBoundaryIntensityRange = (np.percentile(outsideBoundaryValues, 97.5) - 
                                          np.percentile(outsideBoundaryValues, 2.5))
        normalizedOutsideBoundaryIntensity = meanOutsideBoundaryIntensity / meanIntensity
        
        # Boundary saliency
        boundarySaliency = meanInsideBoundaryIntensity - meanOutsideBoundaryIntensity
        normalizedBoundarySaliency = normalizedInsideBoundaryIntensity - normalizedOutsideBoundaryIntensity
        
        # Add properties to the region
        props[k].Circularity = circularity
        props[k].EllipticalDeviation = ellipticalDeviation
        props[k].MassDisplacement = massDisplacement
        props[k].IntegratedIntensity = integratedIntensity
        props[k].MeanIntensity = meanIntensity
        props[k].IntensityDeviation = intensityDeviation
        props[k].IntensityRange = intensityRange
        props[k].MeanInsideBoundaryIntensity = meanInsideBoundaryIntensity
        props[k].InsideBoundaryIntensityDeviation = insideBoundaryIntensityDeviation
        props[k].InsideBoundaryIntensityRange = insideBoundaryIntensityRange
        props[k].NormalizedInsideBoundaryIntensity = normalizedInsideBoundaryIntensity
        props[k].MeanOutsideBoundaryIntensity = meanOutsideBoundaryIntensity
        props[k].OutsideBoundaryIntensityDeviation = outsideBoundaryIntensityDeviation
        props[k].OutsideBoundaryIntensityRange = outsideBoundaryIntensityRange
        props[k].NormalizedOutsideBoundaryIntensity = normalizedOutsideBoundaryIntensity
        props[k].BoundarySaliency = boundarySaliency
        props[k].NormalizedBoundarySaliency = normalizedBoundarySaliency
    
    return props

def labelmatrixToROI(I, L, padding=None, interpType=None, P=None):
    """
    Extract regions from an image given with a labelmatrix as separate images
    such that the major and minor axes of the regions are aligned with the image axes.
    
    Parameters:
    I : ndarray
        Input image
    L : ndarray
        Label matrix
    padding : float, optional
        Padding factor for the regions
    interpType : str, optional
        Interpolation type for region extraction
    P : list, optional
        Pre-computed region properties
        
    Returns:
    R : list
        List of region images
    M : list
        List of region masks
    D : list
        List of distance maps
    """
    if padding is None:
        padding = 1
    
    if interpType is None:
        interpType = 'linear'
    
    # Get region properties if not provided
    if P is None:
        props = {
            'Centroid',
            'Orientation',
            'MajorAxisLength',
            'MinorAxisLength'
        }
        P = measure.regionprops(L, properties=props)
    
    R = []  # Region images
    M = []  # Region masks
    D = []  # Distance maps
    
    # Create interpolator for the image and label
    from scipy.interpolate import RegularGridInterpolator
    
    y = np.arange(I.shape[0])
    x = np.arange(I.shape[1])
    
    # Interpolators for image and label
    iI = RegularGridInterpolator((y, x), I, method=interpType, bounds_error=False, fill_value=0)
    iL = RegularGridInterpolator((y, x), L, method='nearest', bounds_error=False, fill_value=0)
    
    for k in range(len(P)):
        # Get properties
        c = P[k].centroid
        a = P[k].major_axis_length
        b = P[k].minor_axis_length
        t = P[k].orientation
        
        # Calculate sizes for the region
        w = int(round(a * padding))
        h = int(round(b * padding))
        phi = t  # Orientation in radians
        
        # Create grid for sampling
        x_grid = np.arange(-(h/2-0.5), (h/2-0.5)+1)
        y_grid = np.arange(-(w/2-0.5), (w/2-0.5)+1)
        X, Y = np.meshgrid(x_grid, y_grid)
        
        # Apply rotation and translation
        cos_phi = np.cos(phi)
        sin_phi = np.sin(phi)
        
        # Rotation and translation matrix
        U = c[1] + X * cos_phi - Y * sin_phi
        V = c[0] + X * sin_phi + Y * cos_phi
        
        # Sample image and label matrix
        points = np.column_stack([V.flatten(), U.flatten()])
        region = iI(points).reshape(Y.shape)
        regionMask = iL(points).reshape(Y.shape) == P[k].label
        
        # Normalized distance from center
        distance = np.sqrt((2*X/a)**2 + (2*Y/b)**2)
        
        # Replace NaN values
        region[np.isnan(region)] = 0
        regionMask[np.isnan(regionMask)] = False
        
        R.append(region)
        M.append(regionMask)
        D.append(distance)
    
    return R, M, D

def degToRad(degrees):
    """Convert degrees to radians."""
    return degrees * np.pi / 180

def roundToOdd(x):
    """Round a number to the nearest odd integer."""
    return int(np.ceil(x)) + (1 - int(np.ceil(x) % 2))
