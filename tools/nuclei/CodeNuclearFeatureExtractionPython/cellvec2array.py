def cellvec2array(tempclusterfeats):
    """
    Convert a cell array to a numerical array.
    
    Parameters:
    tempclusterfeats : list or array
        List of features that may contain None values
        
    Returns:
    tempclusterfeats2 : ndarray
        Array of numerical values
    """
    if isinstance(tempclusterfeats, list):
        tempclusterfeats2 = np.zeros(len(tempclusterfeats))
        for ii in range(len(tempclusterfeats)):
            try:
                tempclusterfeats2[ii] = tempclusterfeats[ii]
            except:
                tempclusterfeats2[ii] = np.nan
    else:
        tempclusterfeats2 = tempclusterfeats
    
    return tempclusterfeats2
