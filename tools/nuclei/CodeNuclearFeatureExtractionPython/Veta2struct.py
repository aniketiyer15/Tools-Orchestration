import numpy as np

def Veta2struct(nuclei, centroids):
    """
    Convert nuclei boundaries and centroids to structured format.
    
    Parameters:
    nuclei : list
        List of nuclei boundaries
    centroids : ndarray
        Array of centroid coordinates
        
    Returns:
    output : list of dict
        List of structured nuclei data
    """
    output = []
    
    # Check if any empty nuclei
    empty_nuclei = [i for i, n in enumerate(nuclei) if len(n) == 0]
    
    if not empty_nuclei:
        for i in range(len(nuclei)):
            subsetnuclei = np.array(nuclei[i])
            
            output.append({
                'r': subsetnuclei[:, 0].tolist(),
                'c': subsetnuclei[:, 1].tolist(),
                'centroid_r': centroids[i, 1],
                'centroid_c': centroids[i, 0]
            })
    else:
        for i in range(len(nuclei)):
            output.append({
                'r': [],
                'c': [],
                'centroid_r': [],
                'centroid_c': []
            })
    
    return output
