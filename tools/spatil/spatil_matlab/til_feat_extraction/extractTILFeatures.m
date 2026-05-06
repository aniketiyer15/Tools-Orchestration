function extractTILFeatures(info,lympModel,opts)
%EXTRACTTILFEATS Extracts TIL-related features for every compliant tile of
%each image in the dataset.

%% Parameter setup

% Required info
resultFolder=info.resultFolder;
imgFolder=info.imgFolder;
imgExt=getParamVal(info,'imgExt','.tif');
row_col_mode=getParamVal(info,'row_col_mode','rc');
factor=getParamVal(info,'factor',1);
logicalMask=getParamVal(info,'logicalMask',true);
useOpenSlide=getParamVal(info,'requiresOpenSlide',false);

% Getting # imgs
imgList=dir([imgFolder '*' imgExt]);
numImgs=length(imgList);

% Optional args
first=getParamVal(opts,'first',1);
last=getParamVal(opts,'last',numImgs);
alphas=getParamVal(opts,'alphas',[.37,.4,.43]);
list=getParamVal(opts,'list',[]);
saturationLimit=getParamVal(opts,'saturationLim',.055);
redChannelLimit=getParamVal(opts,'redChannelLim',115);
additionalFeats=getParamVal(opts,'additionalFeats',[]);

adjustedValuesLymp=getParamVal(opts,'adjustedValuesLymp',[]);
resizeFactor=getParamVal(opts,'resizeFactor',1);


%% Starting

if useOpenSlide && ~libisloaded('openslidelib')
    openslide_load_library();
end

mnFolder=[resultFolder  '/masks/nuc_seg/'];
epiFolder=[resultFolder '/masks/epi_seg/'];

outputFolder=[resultFolder '/features/TIL_detection/'];
mkdir(outputFolder);

if last==-1
   last=numImgs;
end

if first==-1
    first=numImgs;
    if last==numImgs
        last=1;
    end
end

incr=1;
if first>last
    incr=-1;
end

for i=first:incr:last

    [~,imgName]=fileparts(imgList(i).name);

    if isempty(list) || ismember(erase(imgName,';H&E'),list)
        fprintf('>>>>> Processing image %d: %s\n',i,imgName);

        if useOpenSlide
            slidePtr = openslide_open([imgFolder imgList(i).name]);
        else
            imgInfo=imfinfo([imgFolder imgList(i).name]);
            [~,ind] = max(cat(1,imgInfo.Height));
        end

        files=dir([mnFolder '/' imgName '/*.png']);
        numFiles=size(files,1);

        if numFiles>0
            mkdir([outputFolder imgName]);
        else
            fprintf('-------- Mask files not found!\n')
        end

        %parfor j=1:numFiles
        for j=1:numFiles

            [~,fileName]=fileparts(files(j).name);
            fileName=erase(fileName,["_result","_pannuke"]);
            fileName=replace(fileName,imgExt,'_');

            lympFile=[outputFolder imgName '/' fileName '.mat' ];

            if exist(lympFile,'file')~=2 && exist([outputFolder imgName '/excluded/' fileName '.mat' ],'file')~=2
                %fprintf('//// Reading file %d: %s\n',j,fileName);

                M = imread([mnFolder imgName '/' files(j).name]);
                if size(M,3)>1
                    M=rgb2gray(M);
                end

                tileSize=size(M,1);

                [x,y]=getCoordFromName(imgName,fileName,row_col_mode,factor);

                try
                    if useOpenSlide
                        I = openslide_read_region(slidePtr,y,x,tileSize/resizeFactor,tileSize/resizeFactor,0);
                        I(:,:,1)=[];
                    else
                        I=imread([imgFolder imgList(i).name],'PixelRegion',{[x x+(tileSize/resizeFactor)-1],[y y+(tileSize/resizeFactor)-1]},ind);
                    end

                    if resizeFactor~=1
                        I=imresize(I,resizeFactor);
                    end

                catch ex
                    fprintf(' -> Exception: %s\n',ex.message);
                    fprintf(' -> Error reading tile %d (%s)\n',j,fileName);
                    break
                end

                if (getSaturationPercentage(I)>saturationLimit && ...
                        getRedMetric(I)>redChannelLimit)

                    epiMaskFile=[epiFolder imgName '.png' ];
                    E=[];
                    if exist(epiMaskFile,'file')==2
                        E=imread(epiMaskFile);
                    end

                    I=validateImageSize(I,M);
                    feats=getTILFeaturesFromImage(I,M,E,lympModel,alphas,logicalMask,adjustedValuesLymp);

                    if ~isempty(feats)
                        if ~isempty(additionalFeats)
    
                            for af=additionalFeats
                                if strcmp(af,'locom')
                                    feats.GraphFeats=[];
                                    feats.LocomFeat=[];
        
                                    if size(feats.nucCentroids,1)>=3
                                        feats.GraphFeats=get_graph_features(feats.nucCentroids(:,1),feats.nucCentroids(:,2));
                                        [properties,~] = LNuclear_regionProperties(normalizeStaining(I), double(labelmatrix(bwconncomp(logical(M),4))));
                                        properties([properties.Area]<20)=[];
                                        feats.LocomFeat=getLoCoMFeat(I,[],properties);
                                    end
                                end

                                if strcmp(af,'phenotil')
                                    [feats.phenoTILFeat.contextFeatures_L,...
                                        feats.phenoTILFeat.contextualLabels,...
                                        feats.phenoTILFeat.graphInterplayFeatures_L,...
                                        feats.phenoTILFeat.graphInterplayLabels] = getPhenoTILFeatures_V1(I,feats);
                                end
                            end
                        end
    
                        save(lympFile,'-struct','feats');
                        %parsave(lympFile,feats);
                    end
                end
            end
        end

        if useOpenSlide
            openslide_close(slidePtr)
            clear slidePtr;
        end
    end
end

%feats={'Spatil2Feat_2gr_37','Spatil2Feat_2gr_40','Spatil2Feat_2gr_43',...
%    'Spatil2Feat_4gr_37','Spatil2Feat_4gr_38','Spatil2Feat_4gr_39',...
%    'Spatil2Feat_4gr_40','Spatil2Feat_4gr_43',...
%    'DensFeat','EpiDensFeat','StrDensFeat'};
%numGroups=[2,2,2,4,4,4,4,4,0,0,0];

fprintf('\n======== Feature extraction done! ========\n\n');

end

function J=validateImageSize(I,M)
[hI,wI,~]=size(I);
[hM,wM,~]=size(M);

if hI~=hM || wI~=wM
    J=uint8(zeros(hM,wM,3));
    J(1:hI,1:wI,:)=I;
else
    J=I;
end
end

