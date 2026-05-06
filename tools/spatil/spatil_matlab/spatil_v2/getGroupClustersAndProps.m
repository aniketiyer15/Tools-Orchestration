function [clusters,clusterCentroids,clusterPolygons,areas,densities,edges] = getGroupClustersAndProps(coords,alpha,r)
%BUILDCLUSTERS Summary of this function goes here
%   Detailed explanation goes here

%group.nodes=coords;
edges = getCCGEdges(struct('centroid_r',coords(:,2)','centroid_c',coords(:,1)'), alpha, r);
[~,~,clusters] = networkComponents(edges);

% Discarding clusters with less than 3 nodes
clusters(cellfun(@length,clusters)<=2)=[];

% Getting cluster properties (centroids, polygons, areas, and densities)
[clusterCentroids,clusterPolygons,...
    areas,densities]=getClusterProperties(clusters,coords);

% Removing faulty clusters (Area=0)
idx=find(areas==0);
if ~isempty(idx)
    clusters(idx)=[];
    clusterCentroids(idx,:)=[];
    clusterPolygons(idx)=[];
    areas(idx)=[];
    densities(idx)=[];
end

end

