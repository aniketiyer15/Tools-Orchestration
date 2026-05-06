function edges = getCCGEdges(nodes,alpha,r)
%GETCCGEDGES Summary of this function goes here
%   Detailed explanation goes here
X = [nodes(:).centroid_r; nodes(:).centroid_c];
D = squareform(pdist(X','euclidean'));
edges = triu(D.^-alpha>r,1);

end
