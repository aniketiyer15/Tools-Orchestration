clear;clc;
warning off;

folder='D:\Data\ganglion_cells\';

annotFolder=[folder 'masks/annotations/'];
nucSegmFolder=[folder 'masks/nuc_seg/'];
imgFolder=[folder 'img/'];


annotFiles=dir([annotFolder '*.png']);
numAnnotFiles=length(annotFiles);


nucFeats=[];
nucCentroids=[];
nucLabels=[];

for i=1:numAnnotFiles
    
    I=imread([imgFolder replace(annotFiles(i).name,'_mask.png','.JPG')]);
    M=imread([nucSegmFolder annotFiles(i).name])/255;
    
    NG=imread([annotFolder annotFiles(i).name]);
    G=M-NG;
    %rp=regionprops(logical(G),'Area');
    %drawNucContours(I,G,true)

    G=bwareaopen(G,6000);
    NG=M-uint8(G);
    %drawNucContours(I,G,true)

    [ngCentroids,ngFeatures] = getNucLocalFeatures(I,NG);
    [gCentroids,gFeatures] = getNucLocalFeatures(I,G);

    nucFeats=[nucFeats;ngFeatures;gFeatures];
    nucCentroids=[nucCentroids;ngCentroids;gCentroids];

    nucLabels=[nucLabels;zeros(size(ngFeatures,1),1);ones(size(gFeatures,1),1)];
    
    
end

save('ganglion_cells/data/ganglion_cells.mat',"nucCentroids","nucFeats","nucLabels");
