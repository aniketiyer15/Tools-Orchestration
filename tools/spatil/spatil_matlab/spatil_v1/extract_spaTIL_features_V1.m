% Load any he image in png
addpath(genpath('./libs_depen'))
load('./testimage/32.mat');
I = tileStruct.data;
% Calculate the nuclei mask if not calculated
M=getWatershedMask(I,true,4,10);
% Load the lymp SVM model to identify lymphocytes
lympModel=load(['./libs_depen/models/lymp-tma-svm-matlab.mat']);
% Calculate nuclei features
[nucleiCentroids,nucFeatures,nucFeatNames] = getNucLocalFeatures(I,M);

% Detect the lymphocytes and non-lymphocytes
% Lymphocyte detection is based on: Area,Eccentricity,RatioAxes,MedianRed, EntropyRed,MinIntensity,MaxIntensity
isLymphocyte = (predict(lympModel.linModel,nucFeatures(:,1:7)))==1;
lympCentroids=nucleiCentroids(isLymphocyte==1,:);
nonLympCentroids=nucleiCentroids(isLymphocyte~=1,:);
% plot on image
figure
subplot(1,2,1)
imshow(I);
title('HE image')
subplot(1,2,2)
imshow(I); hold on;
scatter(lympCentroids(:,1),lympCentroids(:,2),'g','LineWidth',1.5)
title('HE - lymphocytes(green)')
% For plotting non-Lymphocytes
scatter(nonLympCentroids(:,1),nonLympCentroids(:,2),'*','r','LineWidth',0.1)

% Extract spaTIL features
[spaFeat,spaFeatNames]=getSpaTILFeatures(lympCentroids,nonLympCentroids);
%% Plot with visual aids
[spaFeat,spaFeatNames]=getSpaTILFeatures_visual(lympCentroids,nonLympCentroids,I);

