function topFeatIdx = getTopFeatures(data,labels,method,numFeat)
%GETTOPFEATURES Summary of this function goes here
%   Detailed explanation goes here

data=normc(data);

switch method
    case 1
        topFeatIdx=mrmr_miq_d(data,labels,numFeat);
    case 2
        topFeatIdx = mrmr_mid_d(data,labels,numFeat);
    case 3
        topFeatIdx = rankfeatures(data',labels,'Criterion','ttest')';
    case 4
        topFeatIdx = rankfeatures(data',labels,'Criterion','entropy')';
    case 5
        topFeatIdx = rankfeatures(data',labels,'Criterion','bhattacharyya')';
    case 6
        topFeatIdx = rankfeatures(data',labels,'Criterion','roc')';
    case 7
        topFeatIdx = rankfeatures(data',labels,'Criterion','wilcoxon')';
end

topFeatIdx=topFeatIdx(1:numFeat);

end

