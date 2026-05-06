import numpy as np
from scipy.spatial import Delaunay, Voronoi
import networkx as nx

def get_graph_features(x, y):
    """
    Calculate graph-based features for nuclear centroids.
    
    Parameters:
    x, y : ndarray
        Coordinates of nuclear centroids
        
    Returns:
    vfeature : ndarray
        Vector of graph features
    GraphFeatureDescription : list
        Descriptions of the features
    """
    # Ensure x and y are flattened arrays
    x = x.flatten()
    y = y.flatten()
    
    # Combine coordinates
    points = np.column_stack((x, y))
    
    # Feature descriptions
    GraphFeatureDescription = [
        'Voronoi Area Std Dev', 'Voronoi Area Average', 'Voronoi Area Min/Max',
        'Voronoi Area Disorder', 'Voronoi Perimeter Std Dev', 'Voronoi Perimeter Average',
        'Voronoi Perimeter Min/Max', 'Voronoi Perimeter Disorder', 'Voronoi Chord Std Dev',
        'Voronoi Chord Average', 'Voronoi Chord Min/Max', 'Voronoi Chord Disorder',
        'Delaunay Side Length Min/Max', 'Delaunay Side Length Std Dev', 'Delaunay Side Length Average',
        'Delaunay Side Length Disorder', 'Delaunay Triangle Area Min/Max', 'Delaunay Triangle Area Std Dev',
        'Delaunay Triangle Area Average', 'Delaunay Triangle Area Disorder', 'MST Edge Length Average',
        'MST Edge Length Std Dev', 'MST Edge Length Min/Max', 'MST Edge Length Disorder',
        'Area of polygons', 'Number of nuclei', 'Density of Nuclei',
        'Avg Dist to 3 Nearest Neighbors', 'Avg Dist to 5 Nearest Neighbors', 'Avg Dist to 7 Nearest Neighbors',
        'Std Dist to 3 Nearest Neighbors', 'Std Dist to 5 Nearest Neighbors', 'Std Dist to 7 Nearest Neighbors',
        'Disorder Dist to 3 Nearest Neighbors', 'Disorder Dist to 5 Nearest Neighbors', 'Disorder Dist to 7 Nearest Neighbors',
        'Avg Nearest Neighbors in 10px Radius', 'Avg Nearest Neighbors in 20px Radius', 'Avg Nearest Neighbors in 30px Radius',
        'Avg Nearest Neighbors in 40px Radius', 'Avg Nearest Neighbors in 50px Radius',
        'Std Nearest Neighbors in 10px Radius', 'Std Nearest Neighbors in 20px Radius', 'Std Nearest Neighbors in 30px Radius',
        'Std Nearest Neighbors in 40px Radius', 'Std Nearest Neighbors in 50px Radius',
        'Disorder Nearest Neighbors in 10px Radius', 'Disorder Nearest Neighbors in 20px Radius', 'Disorder Nearest Neighbors in 30px Radius',
        'Disorder Nearest Neighbors in 40px Radius', 'Disorder Nearest Neighbors in 50px Radius'
    ]
    
    # Initialize feature vector
    vfeature = np.zeros(51)
    
    try:
        # Calculate the Voronoi diagram
        vor = Voronoi(points)
        
        # Extract Voronoi regions
        regions = []
        for region_idx in vor.point_region:
            region = vor.regions[region_idx]
            if -1 not in region and len(region) > 0:
                regions.append(region)
        
        # Identify banned regions (with infinite or extreme values)
        banned = []
        
        # Process each Voronoi region
        area = []
        perimdist = []
        chorddist = []
        
        for i, region in enumerate(regions):
            if i not in banned and len(region) > 0:
                # Get region vertices
                region_vertices = vor.vertices[region]
                
                # Calculate perimeter distances
                for j in range(len(region_vertices) - 1):
                    perimdist.append(np.sqrt(
                        (region_vertices[j, 0] - region_vertices[j+1, 0])**2 +
                        (region_vertices[j, 1] - region_vertices[j+1, 1])**2
                    ))
                perimdist.append(np.sqrt(
                    (region_vertices[-1, 0] - region_vertices[0, 0])**2 +
                    (region_vertices[-1, 1] - region_vertices[0, 1])**2
                ))
                
                # Calculate chord distances
                for j in range(len(region_vertices)):
                    for k in range(j+1, len(region_vertices)):
                        chorddist.append(np.sqrt(
                            (region_vertices[j, 0] - region_vertices[k, 0])**2 +
                            (region_vertices[j, 1] - region_vertices[k, 1])**2
                        ))
                
                # Calculate polygon area
                area.append(polygon_area(region_vertices[:, 0], region_vertices[:, 1]))
        
        # Calculate Voronoi features
        if area:
            vfeature[0] = np.std(area)
            vfeature[1] = np.mean(area)
            vfeature[2] = np.min(area) / np.max(area)
            vfeature[3] = 1 - (1 / (1 + (vfeature[0] / vfeature[1])))
        
        if perimdist:
            vfeature[4] = np.std(perimdist)
            vfeature[5] = np.mean(perimdist)
            vfeature[6] = np.min(perimdist) / np.max(perimdist)
            vfeature[7] = 1 - (1 / (1 + (vfeature[4] / vfeature[5])))
        
        if chorddist:
            vfeature[8] = np.std(chorddist)
            vfeature[9] = np.mean(chorddist)
            vfeature[10] = np.min(chorddist) / np.max(chorddist)
            vfeature[11] = 1 - (1 / (1 + (vfeature[8] / vfeature[9])))
        
        # Calculate Delaunay triangulation
        tri = Delaunay(points)
        
        # Extract edges and triangles
        sidelen = []
        triarea = []
        
        for triangle in tri.simplices:
            t = points[triangle]
            
            # Triangle side lengths
            sides = [
                np.sqrt((t[0, 0] - t[1, 0])**2 + (t[0, 1] - t[1, 1])**2),
                np.sqrt((t[0, 0] - t[2, 0])**2 + (t[0, 1] - t[2, 1])**2),
                np.sqrt((t[1, 0] - t[2, 0])**2 + (t[1, 1] - t[2, 1])**2)
            ]
            sidelen.extend(sides)
            
            # Triangle area
            triarea.append(polygon_area(t[:, 0], t[:, 1]))
        
        # Calculate Delaunay features
        if sidelen:
            vfeature[12] = np.min(sidelen) / np.max(sidelen)
            vfeature[13] = np.std(sidelen)
            vfeature[14] = np.mean(sidelen)
            vfeature[15] = 1 - (1 / (1 + (vfeature[13] / vfeature[14])))
        
        if triarea:
            vfeature[16] = np.min(triarea) / np.max(triarea)
            vfeature[17] = np.std(triarea)
            vfeature[18] = np.mean(triarea)
            vfeature[19] = 1 - (1 / (1 + (vfeature[17] / vfeature[18])))
        
        # Calculate Minimum Spanning Tree
        G = nx.Graph()
        for i in range(len(points)):
            for j in range(i+1, len(points)):
                dist = np.sqrt((points[i, 0] - points[j, 0])**2 + (points[i, 1] - points[j, 1])**2)
                G.add_edge(i, j, weight=dist)
        
        mst = nx.minimum_spanning_tree(G)
        mst_edgelen = [d['weight'] for u, v, d in mst.edges(data=True)]
        
        # Calculate MST features
        if mst_edgelen:
            vfeature[20] = np.mean(mst_edgelen)
            vfeature[21] = np.std(mst_edgelen)
            vfeature[22] = np.min(mst_edgelen) / np.max(mst_edgelen)
            vfeature[23] = 1 - (1 / (1 + (vfeature[21] / vfeature[20])))
        
        # Calculate Nuclear Features
        # Density
        vfeature[24] = sum(area) if area else 0
        vfeature[25] = len(points)
        vfeature[26] = vfeature[25] / vfeature[24] if vfeature[24] > 0 else 0
        
        # Construct distance matrix
        distmat = np.zeros((len(points), len(points)))
        for i in range(len(points)):
            for j in range(len(points)):
                distmat[i, j] = np.sqrt((points[i, 0] - points[j, 0])**2 + (points[i, 1] - points[j, 1])**2)
        
        # Calculate K-NN distances
        DKNN = np.zeros((3, len(points)))
        k_values = [3, 5, 7]
        
        for k_idx, K in enumerate(k_values):
            for i in range(len(points)):
                dists = np.sort(distmat[i, :])
                # Skip the first value (self-distance=0)
                DKNN[k_idx, i] = np.sum(dists[1:K+1]) if len(dists) > K else 0
        
        # Calculate K-NN features
        vfeature[27] = np.mean(DKNN[0, :])
        vfeature[28] = np.mean(DKNN[1, :])
        vfeature[29] = np.mean(DKNN[2, :])
        
        vfeature[30] = np.std(DKNN[0, :])
        vfeature[31] = np.std(DKNN[1, :])
        vfeature[32] = np.std(DKNN[2, :])
        
        vfeature[33] = 1 - (1 / (1 + (vfeature[30] / (vfeature[27] + 1e-10))))
        vfeature[34] = 1 - (1 / (1 + (vfeature[31] / (vfeature[28] + 1e-10))))
        vfeature[35] = 1 - (1 / (1 + (vfeature[32] / (vfeature[29] + 1e-10))))
        
        # Calculate Neighbors in Restricted Radius
        NNRR = np.zeros((5, len(points)))
        r_values = np.arange(10, 51, 10)
        
        for r_idx, R in enumerate(r_values):
            for i in range(len(points)):
                # Count points within radius R, excluding self
                NNRR[r_idx, i] = np.sum(distmat[i, :] <= R) - 1
        
        # Calculate NNRR features
        for r_idx, R in enumerate(r_values):
            if np.sum(NNRR[r_idx, :]) == 0:
                NNRR_av = 0
                NNRR_sd = 0
                NNRR_dis = 0
            else:
                NNRR_av = np.mean(NNRR[r_idx, :])
                NNRR_sd = np.std(NNRR[r_idx, :])
                NNRR_dis = 1 - (1 / (1 + (NNRR_sd / (NNRR_av + 1e-10))))
            
            vfeature[36 + r_idx] = NNRR_av
            vfeature[41 + r_idx] = NNRR_sd
            vfeature[46 + r_idx] = NNRR_dis
    
    except Exception as e:
        # If anything fails, return zeros
        print(f"Error in get_graph_features: {e}")
        vfeature = np.zeros(51)
    
    return vfeature

def polygon_area(x, y):
    """Calculate the area of a polygon using the Shoelace formula."""
    return 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
