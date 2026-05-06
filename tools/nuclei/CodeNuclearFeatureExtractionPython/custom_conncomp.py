import numpy as np

def custom_conncomp(G, Type='strong', OutputForm='vector'):
    """
    Find connected components of a graph.
    
    Parameters:
    G : ndarray
        Adjacency matrix of the graph
    Type : str
        Type of connected components ('strong' or 'weak')
    OutputForm : str
        Form of output ('vector' or 'cell')
        
    Returns:
    bins : ndarray or list
        Component assignments for each node
    binSize : ndarray
        Size of each component
    """
    # Initialize variables
    numNodes = G.shape[0]
    bins = np.zeros(numNodes, dtype=int)
    visited = np.zeros(numNodes, dtype=bool)
    currentComponent = 0
    
    # Depth-first search function
    def dfs(node):
        stack = [node]
        while stack:
            currentNode = stack.pop()
            if not visited[currentNode]:
                visited[currentNode] = True
                bins[currentNode] = currentComponent
                neighbors = np.where(G[currentNode, :])[0]
                stack.extend([n for n in neighbors if not visited[n]])
    
    # Find connected components using DFS
    for i in range(numNodes):
        if not visited[i]:
            currentComponent += 1
            dfs(i)
    
    # Calculate the size of each component
    binSize = np.zeros(currentComponent, dtype=int)
    for i in range(1, currentComponent + 1):
        binSize[i-1] = np.sum(bins == i)
    
    # Convert to cell array if requested
    if OutputForm == 'cell':
        binsCell = []
        for i in range(1, currentComponent + 1):
            binsCell.append(np.where(bins == i)[0])
        bins = binsCell
    
    return bins, binSize
