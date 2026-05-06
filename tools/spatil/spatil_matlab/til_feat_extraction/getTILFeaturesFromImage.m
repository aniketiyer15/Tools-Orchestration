function feats=getTILFeaturesFromImage(I,M,epiMask,lympModel,alphas,logicalMask,adjustedValuesLymp)

if nargin < 6
    logicalMask=true;
end

%featFamilies={};
%featIds=[];

txtAlphas=alphasToText(alphas);

[nucCentroids,nucFeatures,~,nucLabels] = getNucLocalFeatures(I,M,logicalMask);

if isempty(nucCentroids)
    feats=[];
    return;
end

isLymphocyte = (predict(lympModel,nucFeatures(:,1:7)))==1;

if ~isempty(adjustedValuesLymp)
    isLymphocyte=(isLymphocyte & sum(nucFeatures>adjustedValuesLymp.maxValues,2)==0 & sum(nucFeatures<adjustedValuesLymp.minValues,2)==0);
end

%drawNucleiCentroidsByClass(I,nucCentroids,isLymphocyte);

%%%% Features for 2 groups (TILs/non-TILs)

coords_2gr={nucCentroids(isLymphocyte,:),nucCentroids(~isLymphocyte,:),};

for k=1:length(alphas)
    [feats.(['Spatil2Feat_2gr_' txtAlphas{k}]),feats.Spatil2_2gr_names]=getSpaTILFeatures_v2(coords_2gr,5,alphas(k));
    %featFamilies=[featFamilies;['Spatil2Feat_2gr_' txtAlphas{k}]];
    %featIds=[featIds;2];
end

[w,h,~]=size(I);
feats.DentilFeat=getDenTILFeatures_NoImg(w*h,...
    nucCentroids(isLymphocyte,:),...
    nucCentroids(~isLymphocyte,:),...
    nucFeatures(isLymphocyte,1));
%featFamilies=[featFamilies;'DentilFeat'];
%featIds=[featIds;1];


feats.DensFeat=sum(isLymphocyte)/length(isLymphocyte);
%featFamilies=[featFamilies;['Spatil2Feat_2gr_' txtAlphas{k}]];
%featIds=[featIds;0];


%%%% Features for 4 groups(epi & str TILs/non-TILs)

%epiMaskFile=[epiFolder imgName '.png' ];

%if exist(epiMaskFile,'file')==2
if ~isempty(epiMask)    
    
    epiNuc=getEpiNuc(epiMask,nucCentroids,M);
    
    feats.epiNuc=epiNuc;
    feats.EpiDensFeat=sum(isLymphocyte & epiNuc)/sum(epiNuc);
    feats.StrDensFeat=sum(isLymphocyte & ~epiNuc)/sum(~epiNuc);
    
    coords_4gr={...
        nucCentroids(isLymphocyte & epiNuc,:),...
        nucCentroids(~isLymphocyte & epiNuc,:),...
        nucCentroids(isLymphocyte & ~epiNuc,:),...
        nucCentroids(~isLymphocyte & ~epiNuc,:),...
        };
    
    for k=1:length(alphas)
        [feats.(['Spatil2Feat_4gr_' txtAlphas{k}]),feats.Spatil2_4gr_names]=getSpaTILFeatures_v2(coords_4gr,5,alphas(k));
    end
end

feats.nucLabels=nucLabels;
feats.nucCentroids=nucCentroids;
feats.nucFeatures=nucFeatures;
feats.isLymphocyte=isLymphocyte;

end