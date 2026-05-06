%% User parameters

imgFile='Z:\data\JHU_WU_Oropharyngeal_WSI_ITH\20150528_162253.tiff';
modelFile='D:\German\Dropbox\histopat\app\tils_prognosis\lymph_detection_model\models\lymp_svm_matlab_wsi.mat';
y=27350;
x=38650;
nucRad=[4,10];
tileSize=512;
alpha=.42;
r=.185;

%% Reading image

info=imfinfo(imgFile);
[~,ind] = max(cat(1,info.Height));
I=imread(imgFile,'PixelRegion',{[x x+tileSize-1],[y y+tileSize-1]},ind);

%% Generating watershed mask
M=getWatershedMask(I,true,nucRad(1),nucRad(2));

%% Detecting lymphocytes
lympModel=load(modelFile);
[nucCentroids,nucFeatures] = getNucLocalFeatures(I,M);
isLymphocyte = (predict(lympModel.model,nucFeatures(:,1:7)))==1;

%% Organizing data for plotting

numCent=length(nucCentroids);
classes=zeros(1,numCent);
classes(~isLymphocyte)=1;

coords={nucCentroids(isLymphocyte,:),nucCentroids(~isLymphocyte,:)};
numGroups=length(coords);
Mat=cell(numGroups,1);
for i=1:numGroups
    st=struct('centroid_r',coords{i}(:,2)','centroid_c',coords{i}(:,1)');
    [~,~,~,~,groupMatrix] = construct_nodesCluster(st, alpha, r);
    Mat{i}=groupMatrix;
end

%% Plotting!!!

imshow(I); % original
figure;imshow(I);alphamask(logical(M),[0 0 1],.1); % nuc segmentation
%figure;drawNucleiCentroidsByClass(I,nucCentroids,ones(numCent,1)*2); % Plots nuclei as dots using a single color
%figure;drawNucleiCentroidsByClass(I,nucCentroids,classes); % Plots nuclei as dots with diff. color per class.
figure;drawNucContoursByClass(M,I,nucCentroids,classes,3); % Plots nuclei borders with diff. color per class.
figure;drawNucContoursByClass(M,I,nucCentroids,ones(numCent,1)*2,3); % Plots nuclei borders using a single color
figure;drawGraph(I,coords,Mat,2,20,.8,.8,false);