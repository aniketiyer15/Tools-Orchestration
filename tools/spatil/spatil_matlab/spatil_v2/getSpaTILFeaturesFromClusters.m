function [ features,featureNames ] =  getSpaTILFeaturesFromClusters(clusters,coords,neigborhoodSize,groupingThreshold,maxNeigborsInters)
%GETSPATILFEATURESFROMCLUSTERS Summary of this function goes here
%   Detailed explanation goes here


%% Parameter management
if nargin<3
    neigborhoodSize=5;
end

if nargin<4
    groupingThreshold=.0005;
end

% This value defines the maximum number of close neighbors used to compute
% the intersection between clusters. It was set to 5 for performance.
if nargin<5
    maxNeigborsInters=5;
end

%% Variable initialization

numGroups=length(coords);
featureNames=cell(1,numGroups);
clustPerGroup=zeros(1,numGroups);

%% Building clusters
groups=struct;
for i=1:numGroups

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
    
    
    [groups(i).clusters,groups(i).clusterCentroids,...
        groups(i).clusterPolygons,groups(i).areas,...
        groups(i).densities]=getGroupClustersAndProps(coords{i},alpha,r);
    
    groups(i).nodes=coords{i};

     % Getting # of clusters by group
     clustPerGroup(i)=length(groups(i).clusters);
     featureNames{i}=['NumClusters_G' num2str(i)];
end

%% Identifying closest neighbors per group
for i=1:numGroups
     groups(i).neighborsPerGroup=getClosestNeighborsByGroup(groups,i);
end

%% Identifying absolute closest neighbors
maxNumClust=max(clustPerGroup);
for i=1:numGroups
    groups(i).absoluteClosest=getAbsoluteClosestNeighbors(groups,i,maxNumClust);
end

%% Extracting cluster-related features

[densFeat,densFeatNames]=getClusterDensityMeasures_v2(groups);
[intersClustFeat,intersClustFeatNames]=getClusterIntersectionMeasures(groups,maxNeigborsInters);
[richFeat,richFeatNames]=getNeighborhoodMeasures(groups,neigborhoodSize,maxNumClust);

%% Extracting group-related features
[graphFeat,graphFeatNames]=getGraphFeatures(groups);
[intersGroupFeat,intersGroupFeatNames]=getIntersectionGroups(groups);
[groupingFeat,groupingFeatNames]=getGroupingFactorByGroup(groups,groupingThreshold);

%% Cell density measures (not clusterized)
% numCells=zeros(1,numGroups);
% cellDensFeatNames=cell(1,2*numGroups);
% for i=1:numGroups
%     numCells(i)=size(coords{i},1);
%     cellDensFeatNames{i}=['NumCells_G' num2str(i)];
%     cellDensFeatNames{i+numGroups}=['DensCells_G' num2str(i)];
% end
% cellDensFeats=[numCells numCells/sum(numCells)];

%% Compiling features%

features=[clustPerGroup,densFeat,intersClustFeat,richFeat,graphFeat,...
    intersGroupFeat,groupingFeat,...
    ];
    %cellDensFeats];

featureNames=[featureNames,densFeatNames,intersClustFeatNames,...
    richFeatNames,graphFeatNames,intersGroupFeatNames,groupingFeatNames,...
    ];
    %cellDensFeatNames];

end


end

