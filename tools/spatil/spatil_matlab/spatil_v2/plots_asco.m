clear;clc;

imgExt='.tiff';
imgFolder='Z:\data\JHU_WU_Oropharyngeal_WSI_ITH\';
featFolder='D:\German\Data\Oroph\WSI_JHU\';

tileSize=2048;

args.plot='clusters';
args.alpha=.4;

%% Pipeline

args.maskNucFile='example_data/nuclei_mask_1.png';
args.maskEpiFile='example_data/epithelium_mask_1.png';
args.lympDataFile='example_data/lymp_data_1.mat';
I=imread('example_data/image_1.png');

args.plot='graphs';
figure;plotSpaTILv2(I,args);


%% Good prognosis

% imgName='20150528_162253';
% %x=18433; y=47105;
% %x=22529; y=49153;
% x=26625; y=65537;
% 
% imgFile=[imgFolder imgName imgExt];
% info=imfinfo(imgFile);
% [~,ind] = max(cat(1,info.Height));
% 
% I=imread(imgFile,'PixelRegion',{[x x+tileSize-1],[y y+tileSize-1]},ind);
% args.maskNucFile=[featFolder 'masks\MN_seg\' imgName '\' imgName '_x' num2str(x) '_y' num2str(y) '_result.png'];
% args.maskEpiFile=[featFolder 'masks\epi_seg\' imgName '\' imgName '_x' num2str(x) '_y' num2str(y) '_result.png'];
% args.lympDataFile=[featFolder 'features\TIL_detection\' imgName '\' imgName '_x' num2str(x) '_y' num2str(y) '.mat'];
% 
% figure;plotSpaTILv2(args);

%% Poor prognosis

imgName='20150528_173858';
%x=14337; y=16385;
%x=12289; y=16385;
x=16385; y=38913;

imgFile=[imgFolder imgName imgExt];
info=imfinfo(imgFile);
[~,ind] = max(cat(1,info.Height));

I=imread(imgFile,'PixelRegion',{[x x+tileSize-1],[y y+tileSize-1]},ind);
%args.maskNucFile=[featFolder 'masks\MN_seg\' imgName '\' imgName '_x' num2str(x) '_y' num2str(y) '_result.png'];
%args.maskEpiFile=[featFolder 'masks\epi_seg\' imgName '\' imgName '_x' num2str(x) '_y' num2str(y) '_result.png'];
args.lympDataFile=[featFolder 'features\TIL_detection\' imgName '\' imgName '_x' num2str(x) '_y' num2str(y) '.mat'];

figure;plotSpaTILv2(I,args);