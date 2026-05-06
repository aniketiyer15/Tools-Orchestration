function compileTILFeatures(resultFolder,feats,numGroups,opts,overwrite )
%COMPILETILFEATURES Summary of this function goes here
%   Detailed explanation goes here

cases=getFolderList([resultFolder '/features/TIL_detection/']);
numCases=length(cases);
numFeats=length(feats);

imgFolder=getParamVal(opts,'imgFolder','');
imgAltFolder=getParamVal(opts,'imgAltFolder',[]);
imgExt=getParamVal(opts,'imgExt','');

first=getParamVal(opts,'first',1);
last=getParamVal(opts,'last',numCases);

% In case we have tumor or histoqc masks
tumorMaskFolder=getParamVal(opts,'tumorMaskFolder','');
qualityMaskFolder=getParamVal(opts,'qualityMaskFolder','');
maskExt=getParamVal(opts,'maskExt','');
tileSize=getParamVal(opts,'tileSize','');
row_col_mode=getParamVal(opts,'row_col_mode','rc');
factor=getParamVal(opts,'factor',1);

if nargin<5
    overwrite=false;
end


outFolder=[resultFolder '/features/CompiledTILFeat/'];
mkdir(outFolder);

incr=1;
if first>last
    incr=-1;
end

for i=first:incr:last
    
    caseName=erase(cases(i).name,'.mat');
    fprintf('Processing image %d: %s\n',i,caseName);


    imgPath=[imgFolder caseName imgExt];
    if exist(imgPath,'file')~=2
        imgPath=[imgAltFolder caseName imgExt];
    end
    
    outFile=[outFolder cases(i).name '.mat'];
    
    if exist(outFile,'file')~=2 || overwrite
        featData=[];
        
        files=dir([resultFolder '/features/TIL_detection/' cases(i).name '/*.mat']);
        numFiles=length(files);
        for j=1:numFeats
            featData.(['all' feats{j}])=[];
        end
        
        tumorMaskScale=-1;
        if ~isempty(tumorMaskFolder)
            %[tumorMask,tumorMaskScale]=getTissueMask([tumorMaskFolder caseName maskExt],[imgFolder caseName imgExt]);
            %if tumorMaskScale~=-1
            %    featData.hasTumor=zeros(numFiles,1);
            %end
            
            tumorMask=zeros(numFiles,1);
            maskPath=[tumorMaskFolder caseName maskExt];
            if exist(maskPath,'file')==2
                %tumorMask=imread(maskPath);
                %tumorMaskScale=16;

                try
                    [tumorMask,tumorMaskScale]=getTissueMask(maskPath,imgPath);
                catch err
                    fprintf('Image %s not found. Please check and update the data location.\n',caseName);
                    continue;
                end
            else
                fprintf(' > Warning: No tumor mask found!\n');                
            end
            
        end
        
        qualityMaskScale=-1;
        if ~isempty(qualityMaskFolder)
            %[qualityMask,qualityMaskScale]=getTissueMask([qualityMaskFolder caseName maskExt],[imgFolder caseName imgExt]);
            %if qualityMaskScale~=-1
            %    featData.hasGoodQuality=zeros(numFiles,1);
            %end
            
            qualityMask=zeros(numFiles,1);
            maskPath=[qualityMaskFolder caseName maskExt];
            if exist(maskPath,'file')==2
                %qualityMask=imread(maskPath);
                %qualityMaskScale=16;
                
                try
                    [qualityMask,qualityMaskScale]=getTissueMask(maskPath,imgPath);
                catch err
                    fprintf('Image %s not found. Please check and update the data location.\n',caseName);
                    continue;
                end

            else
                fprintf(' > Warning: No quality mask found!\n');                
            end
            
        end
        
        for j=1:numFiles
            %fprintf('///Processing file %d: %s\n',j,files(j).name);
            data=load([resultFolder  '/features/TIL_detection/' cases(i).name '/' files(j).name]);
            
            for k=1:numFeats
                f=['all' feats{k}];
                
                ft=data.(feats{k});
                if numGroups(k)==2 && length(ft)>350
                    ft=ft(:,1:end-4);
                elseif numGroups(k)==4 && length(ft)>1172
                    ft=ft(:,1:end-8);
                end
                %featData.(f)=[featData.(f); data.(feats{k})];
                try
                    featData.(f)=[featData.(f); ft];
                catch
                    nfeat=size(featData.(f),2);
                    featData.(f)=[featData.(f); zeros(1,nfeat)];
                end
            end
            
            if tumorMaskScale~=-1
                featData.hasTumor(j)=isTileInMask(caseName,files(j).name,tumorMask,tileSize,tumorMaskScale,row_col_mode,factor);
            end
            
            %plotTile([imgFolder caseName imgExt],caseName,files(j).name,data.nucCentroids,row_col_mode,factor,tileSize)
            if qualityMaskScale~=-1
                featData.hasGoodQuality(j)=isTileInMask(caseName,files(j).name,qualityMask,tileSize,qualityMaskScale,row_col_mode,factor);
            end
        end
        
        if numFiles>0
            for j=1:numFeats
                if numGroups(j)~=0
                    featData.sortedListPCA.(feats{j})=sortElementsByPCA(featData.(['all' feats{j}]));
                end
            end
        else
            fprintf('>>>> Warning: Case %s is empty\n',caseName);
        end
        
        if numFiles>0
            %save(outFile,'-struct','featData','-append');
            save(outFile,'-struct','featData');
        end
    end
end

end



% function [inMask,x,y,mx,my]=isTileInMask(caseName,fileName,M,tileSize,maskScale,mode,factor)
%
% inMask=0;
% w=tileSize/maskScale;
%
% [~,fileName]=fileparts(fileName);
% [y,x]=getCoordFromName(caseName,fileName,mode,factor);
%
% x=x/maskScale;
% y=y/maskScale;
%
% if x==0
%     x=1;
% end
%
% if y==0
%     y=1;
% end
%
% [maskH,maskW]=size(M);
%
% mx=x+w;
% if mx>maskW
%     mx=maskW;
% end
%
% my=y+w;
% if my>maskH
%     my=maskH;
% end
%
% N=M(y:my,x:mx);
% if sum(sum(N))/numel(N)>0.4
%     inMask=1;
% end
%
% %plotTileLocationInMask(M,N,x,y,mx,my)
%
% end

% function plotTileLocationInMask(M,N,x,y,mx,my)
%   subplot(1,2,1),
%   imshow(N)
%
%   subplot(1,2,2),
%   imshow(M);hold on;
%   plot(x,y, 'b*');
%   plot(mx,my, 'b*');
%   hold off;
% end

function plotTile(imgFile,caseName,fileName,nucCentroids,row_col_mode,factor,tileSize)
[~,fileName]=fileparts(fileName);
[y,x]=getCoordFromName(caseName,fileName,row_col_mode,factor);
I=readPatchFromWSI(imgFile,x,y,tileSize,tileSize);
figure;drawNucleiCentroidsByClass(I,nucCentroids);
end