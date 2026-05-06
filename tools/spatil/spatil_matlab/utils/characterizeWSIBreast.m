function characterizeWSIBreast(featFolder,feats,numGroups)
%CHARACTERIZEWSI_TILS Summary of this function goes here
%   Detailed explanation goes here


ctrs = .05:0.1:.95;

numFeats=length(feats);
folder = [featFolder '/features/CompiledTILFeat/'];
cases=dir([featFolder '/features/CompiledTILFeat/*.mat']);
numCases=length(cases);

listCases={};

for j=1:numFeats
    stats.('All').(feats{j})=[];
end

for i=1:numCases
    fprintf('Processing case %d: %s\n',i,cases(i).name);
    data=load([folder cases(i).name]);
    numElements=size(data.(['all' feats{1}]),1);
    
    if numElements>0
        
        listCases=[listCases; erase(cases(i).name,'.mat') ];
        
        for j=1:numFeats
            
            M=data.(['all' feats{j}]);
            
            if numGroups(j)==1
                stats.('All').(feats{j})=[stats.('All').(feats{j}); getDensFeats(M,ctrs)];
            else
                stats.('All').(feats{j})=[stats.('All').(feats{j}); getFeatureStats(M)];
            end
        end
    end
end

save([featFolder '../SpaTIL_2_Breast.mat'],'stats','listCases');

end

