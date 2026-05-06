function [pval,hr,ci_up,ci_low,statSign,fig] = runPermutationTestKM(features,event,eventTime,opts)
%RUNPERMUTATIONTESTKM Gets a cross-validated Kaplan-Meier curve with
%respective p-value and hazard ratio, and then run a permutation test that
%generates the null-distribution of the cross-validated log-rank statistic.

if nargin<4
    opts=[];
end

numIterations=getParamVal(opts,'numIterations',100);
print=getParamVal(opts,'print',true);

%% Cross-validated Kaplan-Meier curve
opts.print=false;
[pval,hr,ci_up,ci_low,lrank,labels,fig] = runKMCrossVal_Rnd(features,event,eventTime,opts);

%% Permutation test

opts.plot=false;
numItems=length(event);
lrank_perm=zeros(numIterations,1);
%p_perm=zeros(numIterations,1);
for i=1:numIterations
    features_perm = features(randperm(numItems),:);
    [~,~,~,~,lrank_perm(i)]= runKMCrossVal_Rnd(features_perm,event,eventTime,opts);
end

statSign=sum(lrank_perm>=lrank)/numIterations;

if print
    fprintf('\t p-val = %.4f, HR = %.4f (%.4f - %.4f), StatSignLev=%.2f, iterations=%d\n',pval,hr,ci_low,ci_up,statSign,numIterations);
end

end
