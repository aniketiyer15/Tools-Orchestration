clear;clc;

tileSize=2800;

subtileSize=600;
subtileCoords=[800,1100];

I=imread('D:\Data\ganglion_cells\figs\2012_1013_091623_123.png');
N=~imread('D:\Data\ganglion_cells\figs\2012_1013_091623_123_N_mask.png')>0;
NG=~imread('D:\Data\ganglion_cells\figs\2012_1013_091623_123_NG_mask.png')>0;


I=I(1:tileSize,1:tileSize,:);
N=N(1:tileSize,1:tileSize);
NG=NG(1:tileSize,1:tileSize);

G=N-NG;

outfolder='C:\Users\user\Desktop\';

%%original image

%imshow(I);
%saveFigure(gcf,[outfolder 'fig0.png']);

imshow(I(subtileCoords(2):subtileCoords(2)+subtileSize,subtileCoords(1):subtileCoords(1)+subtileSize,:));
saveFigure(gcf,[outfolder 'fig0_1.png']);


%% All nuclei

 figure;imshow(I);
 hold on;
 plotBorders(N,5,'r');
 hold off;
% saveFigure(gcf,[outfolder 'fig1.png']);


figure;imshow(I(subtileCoords(2):subtileCoords(2)+subtileSize,subtileCoords(1):subtileCoords(1)+subtileSize,:));
hold on;
plotBorders(N(subtileCoords(2):subtileCoords(2)+subtileSize,subtileCoords(1):subtileCoords(1)+subtileSize),20,'r');
hold off
%saveFigure(gcf,[outfolder 'fig1_1.png']);

%% types

% figure;imshow(I);
% hold on;
% plotBorders(NG,5,'g');
% plotBorders(G,5,'b');
% hold off;
% saveFigure(gcf,[outfolder 'fig2.png']);


figure;imshow(I(subtileCoords(2):subtileCoords(2)+subtileSize,subtileCoords(1):subtileCoords(1)+subtileSize,:));
hold on;
plotBorders(NG(subtileCoords(2):subtileCoords(2)+subtileSize,subtileCoords(1):subtileCoords(1)+subtileSize),20,'g');
plotBorders(G(subtileCoords(2):subtileCoords(2)+subtileSize,subtileCoords(1):subtileCoords(1)+subtileSize),20,'b');
hold off;
%saveFigure(gcf,[outfolder 'fig2_1.png']);



function plotBorders(M,thickness,color)

BW=im2bw(logical(M),.05);
boundaries = bwboundaries(BW);
numNuc = size(boundaries,1);

for k=1:numNuc
    b = boundaries{k};
    plot(b(:,2),b(:,1),'LineWidth',thickness,'color',color);
end


end





