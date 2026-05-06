import numpy as np

def pca_lab(X, no_dims=None):
    """
    Perform Principal Component Analysis.
    
    Parameters:
    X : ndarray
        Data matrix of size n x p (n samples, p features)
    no_dims : int or float, optional
        Number of dimensions for the embedding
        
    Returns:
    mappedX : ndarray
        Projected data
    mapping : dict
        Information about the PCA mapping
    """
    if no_dims is None:
        no_dims = 2
    
    # Make sure data is zero mean
    mapping = {}
    mapping['mean'] = np.mean(X, axis=0)
    X = X - mapping['mean']
    
    # Compute covariance matrix
    if X.shape[1] < X.shape[0]:
        C = np.cov(X, rowvar=False)
    else:
        C = (1 / X.shape[0]) * (X.T @ X)
    
    # Handle NaN and Inf values
    C[np.isnan(C)] = 0
    C[np.isinf(C)] = 0
    
    # Perform eigendecomposition
    eigenvalues, eigenvectors = np.linalg.eigh(C)
    
    # Sort eigenvectors in descending order of eigenvalues
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    # Determine number of components to keep
    if no_dims < 1:
        cumsum = np.cumsum(eigenvalues) / np.sum(eigenvalues)
        no_dims = np.where(cumsum >= no_dims)[0][0] + 1
        print(f'Embedding into {no_dims} dimensions.')
    
    if no_dims > eigenvectors.shape[1]:
        no_dims = eigenvectors.shape[1]
        print(f'Target dimensionality reduced to {no_dims}.')
    
    # Select top eigenvectors
    eigenvectors = eigenvectors[:, :no_dims]
    eigenvalues = eigenvalues[:no_dims]
    
    # Apply mapping to the data
    if not (X.shape[1] < X.shape[0]):
        eigenvectors = X.T @ eigenvectors
        eigenvectors = eigenvectors / np.sqrt(X.shape[0] * eigenvalues[None, :])
    
    mappedX = X @ eigenvectors
    
    # Store information for out-of-sample extension
    mapping['M'] = eigenvectors
    mapping['lambda'] = eigenvalues
    
    # For compatibility with original MATLAB code
    b = [{'M': np.column_stack([eigenvectors[:, 0], eigenvectors[:, 1]]), 'lambda': [eigenvalues[0], eigenvalues[1]]}]
    
    return mappedX, b
