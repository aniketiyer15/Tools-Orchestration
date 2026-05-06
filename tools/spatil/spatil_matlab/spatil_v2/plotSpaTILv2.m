function plotSpaTILv2(I,args)
%PLOTSPATILV2 Summary of this function goes here
%   Detailed explanation goes here

[h,w,~]=size(I);

maskNucFile=getParamVal(args,'maskNucFile','');
maskEpiFile=getParamVal(args,'maskEpiFile','');
lympDataFile=getParamVal(args,'lympDataFile','');
numGroups=getParamVal(args,'numGroups',2);
plot=getParamVal(args,'plot','image');
alpha=getParamVal(args,'alpha',.42);
r=getParamVal(args,'r',.185);
lympVector=getParamVal(args,'lymp',[]);
epiNucVector=getParamVal(args,'epiNuc',[]);
thickness=getParamVal(args,'thickness',5);

overlayColor=getParamVal(args,'overlayColor',[0 1 1]);
overlayAlpha=getParamVal(args,'overlayAlpha',1);

nucCentroidsVector=getParamVal(args,'nucCentroids',[]);
markerSize=getParamVal(args,'markerSize',15);
markerAlpha=getParamVal(args,'makerAlpha',.8);
args.fillAlpha=getParamVal(args,'fillAlpha',.3);
args.lineWidth=getParamVal(args,'lineWidth',3);
args.lineAlpha=getParamVal(args,'lineAlpha',.4);
args.useBlackLine=getParamVal(args,'useBlackLine',true);



%args.plotSingleGroup=getParamVal(args,'plotSingleGroup',false);


%% Showing original image

if strcmp(plot,'image')
    imshow(I); % Shows the tile
    return;
end

%% Nuclei mask

if ~isempty(maskNucFile)
    MN=imread(maskNucFile);
    if size(MN,3)>1
        MN(:,:,1:2)=[];
    end
    MN=imbinarize(MN,graythresh(MN));
else
    MN=zeros(h,w);
end

if strcmp(plot,'nuclei_alpha')
    %imshow(imoverlay(I,MN,[0 1 0])); % Overlays nuclei (no alpha)
    imshow(I); alphamask(logical(MN),overlayColor,overlayAlpha); % Overlays nuclei (with alpha)
    return;
end

%% Epithelium mask

if strcmp(plot,'epithelium')
    
    ME=imread(maskEpiFile);
    if size(ME,3)>1
        ME=rgb2gray(ME);
    end
    %ME=imresize(ME,4);
    
    imshow(I); alphamask(logical(ME),overlayColor,overlayAlpha); % Overlays epithelium (with alpha)
    return;
end

%% Reading lymphocyte-related data

if strcmp(lympDataFile,'')
    data.nucCentroids=nucCentroidsVector;
    if ~isempty(lympVector)
        data.isLymphocyte=lympVector;
    end
    if ~isempty(epiNucVector)
        data.epiNuc=epiNucVector;
    end    
else
    data=load(lympDataFile);
end

if isfield(data,'isLymphocyte')
    if numGroups==4 && isfield(data,'epiNuc')
        classes=getEpiStrLympClasses(data.isLymphocyte,data.epiNuc);
    else
        classes=getEpiStrLympClasses(data.isLymphocyte);
    end
end
numCent=length(data.nucCentroids);

if strcmp(plot,'nuclei_borders')
    drawNucContoursByClass(MN,I,data.nucCentroids,ones(numCent,1)*4,thickness); % Plots nuclei borders using a single color
    return;
end

if strcmp(plot,'nuclei_dots')
    drawNucleiCentroidsByClass(I,data.nucCentroids,ones(numCent,1)*3,markerSize); % Plots nuclei as dots using a single color
    return;
end

if strcmp(plot,'nuclei_dots_multi')
    drawNucleiCentroidsByClass(I,data.nucCentroids,classes,markerSize); % Plots nuclei as dots with diff. color per class.
    return;
end

if strcmp(plot,'nuclei_borders_multi')
    drawNucContoursByClass(MN,I,data.nucCentroids,classes,5); % Plots nuclei borders with diff. color per class.
    return;
end

%% Delaunay

if strcmp(plot,'delaunay')
    
    imshow(I);
    hold on;
    DT = delaunay(data.nucCentroids(:,1),data.nucCentroids(:,2));
    triplot(DT,data.nucCentroids(:,1),data.nucCentroids(:,2));
    hold off;
    
    return;
end

%% Cell cluster graphs

if numGroups==4 && isfield(data,'epiNuc')
    coords= {
        data.nucCentroids(~data.isLymphocyte & data.epiNuc,:),...
        data.nucCentroids(data.isLymphocyte & ~data.epiNuc,:),...
        data.nucCentroids(data.isLymphocyte & data.epiNuc,:),...
        data.nucCentroids(~data.isLymphocyte & ~data.epiNuc,:),...
        };
elseif numGroups==2
    coords= {
        data.nucCentroids(~data.isLymphocyte,:),...
        data.nucCentroids(data.isLymphocyte,:),...
        };
else
    coords={data.nucCentroids};
end


% if args.plotSingleGroup
%     coords={
%         data.nucCentroids(data.isLymphocyte,:),...
%         };
% end

numGroups=length(coords);

% Mat=cell(numGroups,1);
% for i=1:numGroups
%     [~,~,~,~,groupMatrix] = construct_nodesCluster(struct('centroid_r',coords{i}(:,2)','centroid_c',coords{i}(:,1)'), alpha, r);
%     Mat{i}=groupMatrix;
% end

clusters=cell(numGroups,1);
centroids=cell(numGroups,1);
edges=cell(numGroups,1);
for j=1:numGroups
    [clusters{j},centroids{j},~,~,~,edges{j}]=getGroupClustersAndProps(coords{j},alpha,r);
    M{j,1}={1:size(centroids{j},1)};
end


if strcmp(plot,'graphs')
    %drawGraph(I,coords,M);
    drawGraph(I,coords,edges,args.lineWidth,markerSize,args.lineAlpha,markerAlpha,args.useBlackLine);
    return;
end


if strcmp(plot,'clusters')
    plotClusters(I,coords,clusters,args);
    return;
end

if strcmp(plot,'families')
    plotClusters(I,centroids,M,args);
    return;
end


end

function val=getParamVal(args,name,default)
if ~isfield(args,name)
    val=default;
else
    val=args.(name);
end
end

