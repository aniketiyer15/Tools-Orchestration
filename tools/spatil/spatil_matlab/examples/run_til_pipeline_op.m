warning off;
clear; clc;

opts=[];
%% User params

%%%%%%%
% Note: cohort_b appears to have a different resolution!
%%%%%%%



dataset='rtog_0522_new'; %'tcga_oc'
baseImgDir='Z:\'; %'G:\CCIPD_data\oropharynx\';
baseFeatDir='D:\Data\head_neck\';
useList=false;


dataset='ccf_new'; %'tcga_oc'
baseImgDir='D:\Data\head_neck\oropharynx\CCF\images\'; %'G:\CCIPD_data\oropharynx\';
baseFeatDir='D:\Data\head_neck\';
useList=false;

imgFolder='D:\Data\head_neck\oropharynx\CCF\images\';


useAdjustedLympModel=false;
overwriteCompiled=false;
useQCMasks=true;


processes={...
    %'RemoveCorruptFiles',...
    'FeatExtraction',...
    'RemoveProblematicTiles',...
    'FeatureCompilation',...
    'PatientCharacterization',...
    };


%opts.additionalFeats={'phenotil','locom'};

%opts.first=206;
%opts.last=-1;

feats={'Spatil2Feat_2gr_37','Spatil2Feat_2gr_40','Spatil2Feat_2gr_43',...
    'DensFeat','DentilFeat',...
    %'Spatil2Feat_4gr_37','Spatil2Feat_4gr_40','Spatil2Feat_4gr_43',...
    %'EpiDensFeat','StrDensFeat',...
    };
%numGroups=[2,2,2,4,4,4,1,1,1,1];
numGroups=[2,2,2,0,1];


%% Initializing variables

fprintf('<<<<<<< Processing dataset %s >>>>>>>\n\n',dataset);

info=getOPDatasetInfo(dataset,baseImgDir,baseFeatDir);

if ~isempty(imgFolder)
    info.imgFolder=imgFolder;
end

%opts.saturationLim=.055;
%opts.alphas=[.37,.4,.43];
samplePerc='20';
periTum=[];

if useList
    load('data/listCases.mat');
    opts.list=listCases.(erase(dataset,'_new'));
end

%%


if ismember('RemoveCorruptFiles',processes)
    removeCorruptFiles(info.resultFolder);
end

if ismember('FeatExtraction',processes)

    computerName=getenv('COMPUTERNAME');
    if strcmp(computerName,'LAPTOPGERMAN')
        modelFolder='D:\Data\German\Dropbox\histopat\app\tils_prognosis\lymph_detection_model\models\';
    elseif strcmp(computerName,'SOMAI-90VC5K3') % institution_d desktop
        modelFolder='D:\Dropbox\histopat\app\tils_prognosis\lymph_detection_model\models\';
    else
        modelFolder='D:\German\Dropbox\histopat\app\tils_prognosis\lymph_detection_model\models\';
    end

    modelData=load([modelFolder 'lymp_svm_matlab_wsi.mat']);

    if useAdjustedLympModel
        opts.adjustedValuesLymp=load([modelFolder 'adjusted_values.mat']);
    end

    extractTILFeatures(info,modelData.model,opts);
end

if ismember('RemoveProblematicTiles',processes)
    removeProblematicTiles(info.resultFolder);
end

if ismember('FeatureCompilation',processes)
    compileTILFeatures(info.resultFolder,feats,numGroups,info,overwriteCompiled);
end

if ismember('PatientCharacterization',processes)
    characterizeWSI_OP(info.resultFolder,dataset,feats,numGroups,samplePerc,periTum,useQCMasks);
end