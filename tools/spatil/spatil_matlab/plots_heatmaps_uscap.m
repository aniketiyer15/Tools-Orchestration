
tileSize=2048;

featIdx=4; %2587 > 

dataFolder='H:\data\head_neck\misc\UH_IO\';
images={'IO_HNSCC_10','IO_HNSCC_12'}; %low vs high
ext='.tif';


featSet='Spatil2Feat_2gr_37';

expansion=10;
%%


[M,I]=generateHeatMap(dataFolder,images{1},ext,tileSize,featSet,featIdx);
[N,J]=generateHeatMap(dataFolder,images{2},ext,tileSize,featSet,featIdx);

%%

minVal=min(min(min(N)),min(min(M)));
maxVal=max(max(max(N)),max(max(M)));

X = (M - minVal) / (maxVal-minVal);
X(isnan(X))=0;

plotHeatmap(X,expansion)
%plotHeatmap(X,round(size(I,1)/size(X,1)),I)


Y = (N - minVal) / (maxVal-minVal);
Y(isnan(Y))=0;


plotHeatmap(Y,expansion)
%plotHeatmap(Y,round(size(J,1)/size(J,1)),J)


%%

function [M,I]=generateHeatMap(dataFolder,img,ext,tileSize,featSet,featIdx)

info=imfinfo([dataFolder 'images/' img ext]);

I=imread([dataFolder 'images/' img ext],10);

imgW=max([info.Width]);
imgH=max([info.Height]);

rows=ceil(imgH/tileSize);
cols=ceil(imgW/tileSize);

M=nan(rows,cols);

folderContents = dir([dataFolder 'features/TIL_detection/' img '/*.mat']);
numFiles=length(folderContents);

for k=1:numFiles
    
    [~, filename, ~] = fileparts(folderContents(k).name);
    [r,c]=getCoordFromName(img,filename,'rc',1/tileSize);

    data=load([dataFolder 'features/TIL_detection/' img '/' folderContents(k).name]);
    M(r,c)=data.(featSet)(featIdx);

end

end

function plotHeatmap(X,size,I)

if nargin>2
    figure;imshow(I)
    hold on
    a=imshow(kron(X,ones(size)));
    colormap jet
    a.AlphaData = 0.7;
    hold off
else
    figure;imshow(kron(X,ones(size)));
    colormap jet
end


end

