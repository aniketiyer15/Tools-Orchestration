function characterizeWSI_OP(resultFolder,dataset,feats,numGroups,samplePerc,periTum,useQCMasks)
%CHARACTERIZEWSI_TILS Summary of this function goes here
%   Detailed explanation goes here

if nargin<6
    periTum=[{'30'},{'60'},{'90'}];
end

if nargin<7
    useQCMasks=false;
end

%folder=[resultFolder 'features\CompiledTILFeat_oldmodel\'];
folder=[resultFolder 'features\CompiledTILFeat\'];

ctrs = .05:0.1:.95;

numFeats=length(feats);
numPeriTum=numel(periTum);

cases=dir([folder '*.mat']);
numCases=length(cases);

listCases={};

%noTumorIdx=[];
noTumorCases={};%[noTumorCases;{list{j}}];

for j=1:numFeats
    stats.('All').(feats{j})=[];
    stats.('tumor').(feats{j})=[];
    
    for k=1:numPeriTum
        stats.(['periTum_' periTum{k}]).(feats{j})=[];
    end
    
    if numGroups(j)>0
        stats.(['PCA_' samplePerc]).(feats{j})=[];
        stats.(['Rnd_' samplePerc]).(feats{j})=[];
    end
end

for i=1:numCases
    
    fprintf('Processing case %d: %s\n',i,cases(i).name);
    data=load([folder cases(i).name]);

    useCuratedTiles=useQCMasks && isfield(data,'hasGoodQuality');

    if useCuratedTiles
        numElements=sum(data.hasGoodQuality);
        if isfield(data,'hasTumor')
            data.hasTumor=data.hasTumor(data.hasGoodQuality==1);
        end
    else
        numElements=size(data.(['all' feats{1}]),1);
    end

    if numElements>0 

        caseName=erase(cases(i).name,'.mat');
        listCases=[listCases; caseName ];
        
        numSamples=round(numElements*str2double(samplePerc)/100);
        rndIdx = datasample(1:numElements,numSamples,'Replace',false);
        
        hasTumor=isfield(data,'hasTumor') && sum(data.hasTumor)>0;
        hasPeriTum=isfield(data,'periTum');
        
        if ~hasTumor 
            %noTumorIdx=[noTumorIdx;i];
            noTumorCases=[noTumorCases;caseName];
        end
        
        for j=1:numFeats
            
            M=data.(['all' feats{j}]);

            if useCuratedTiles
                M=M(data.hasGoodQuality==1,:);
            end

            if hasTumor
                N=M(data.hasTumor==1,:);
                if hasPeriTum
                    for k=1:numPeriTum
                        P.(['t_' periTum{k}])=M(data.periTum.(['t_' periTum{k}])==1,:);
                    end
                end
            end
            
            if numGroups(j)==0
                stats.('All').(feats{j})=[stats.('All').(feats{j}); getDensFeats(M,ctrs)];
                
                if hasTumor
                    stats.('tumor').(feats{j})=[stats.('tumor').(feats{j}); getDensFeats(N,ctrs)];
                    if hasPeriTum
                        for k=1:numPeriTum
                            stats.(['periTum_' periTum{k}]).(feats{j})=[stats.(['periTum_' periTum{k}]).(feats{j});getDensFeats(P.(['t_' periTum{k}]),ctrs)];
                        end
                    end
                end
            else
                if i==35
                    disp(j);
                end
                stats.('All').(feats{j})=[stats.('All').(feats{j}); getFeatureStats(M)];
                stats.(['Rnd_' samplePerc]).(feats{j})=[stats.(['Rnd_' samplePerc]).(feats{j}); getFeatureStats(M(rndIdx,:))];

                % Note: If we want to use PCA and QC masks, we need to
                % create a function that adjusts the PCA indices
                % accordingly. Because of time restrictions, for now, we
                % are ignoring PCA when we use QC masks.

                if ~useCuratedTiles 
                    pcaIdx=data.('sortedListPCA').(feats{j});
                    stats.(['PCA_' samplePerc]).(feats{j})=[stats.(['PCA_' samplePerc]).(feats{j}); getFeatureStats(M(pcaIdx(1:numSamples),:))];
                end
                
                if hasTumor
                    stats.('tumor').(feats{j})=[stats.('tumor').(feats{j}); getFeatureStats(N)];
                    if hasPeriTum
                        for k=1:numPeriTum
                            stats.(['periTum_' periTum{k}]).(feats{j})=[stats.(['periTum_' periTum{k}]).(feats{j});getFeatureStats(P.(['t_' periTum{k}]))];
                        end
                    end
                end
            end
        end
    else
        fprintf('  >  Warning: The image has no good quality tiles\n');
    end
end

dataset=erase(dataset,'_new');

if useQCMasks
    dataset=[dataset '_qc'];
else
    dataset=[dataset '_nqc'];
end

%save([folder '../TILFeats_' erase(dataset,'_new') '_oldmodel.mat'],'stats','listCases','noTumorCases');
save([folder '../TILFeats_' dataset '.mat'],'stats','listCases','noTumorCases');

end

