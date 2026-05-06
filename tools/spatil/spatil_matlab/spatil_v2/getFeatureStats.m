function stats = getFeatureStats(featVector,subset)
%GETFEATURESTATS Summary of this function goes here
%   Detailed explanation goes here

numStats=4;
if nargin<2
    subset=false;
    numStats=8;
end


[r,c]=size(featVector);

if r==0
    stats = nan(1,c*numStats);
elseif subset
    stats=[nanmean(featVector,1),nanstd(featVector,0,1),...
        nanmedian(featVector,1),max(featVector,[],1)-min(featVector,[],1),...
        ];
else
    stats=[nansum(featVector,1),nanmean(featVector,1),nanstd(featVector,0,1),...
        nanmedian(featVector,1),max(featVector,[],1),min(featVector,[],1),...
        kurtosis(featVector,1,1),skewness(featVector,1,1) ];
end

end

