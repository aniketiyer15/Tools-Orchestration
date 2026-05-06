clear;clc;

%folder='\\CCIPD-COMP-064\oropharynx\Houston2\';
%folder='D:\Data\head_neck\oropharynx\Houston_Visium\';

folder='C:\Users\Administrator\OneDrive - institution_d University\DATA\larynx\houston\';
outputFolder='C:\Users\Administrator\OneDrive - institution_d University\DATA\larynx\houston_feats\';
ext='.svs';

%%

files=dir([folder '\*' ext]);
numFiles=length(files);

mkdir([outputFolder 'ocr/']);

data=[];

for i=1:numFiles
    imgName=erase(files(i).name,ext);
    outFile=[outputFolder 'ocr/' erase(files(i).name,ext) '.png'];
    if exist(outFile,'file')~=2    
        info=imfinfo([folder '/' files(i).name]);
        ind=find(~strcmp({info.Compression},'JPEG'));
    
        I=imread([folder '/' files(i).name],ind);
        imwrite(I,outFile);
    else
        I=imread(outFile);
    end

    J=rgb2gray(I);
    BW=bwareafilt(~imbinarize(J,graythresh(J)), [140,2000]);
    txt=ocr(BW);
    %erase(text,'↵')
    data=[data;[ {imgName} {replace(txt.Text,newline,' ')}]];
    
end

data=strtrim(data);