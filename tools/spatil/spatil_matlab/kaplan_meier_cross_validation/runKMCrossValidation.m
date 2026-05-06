function [pval,hr,ci_up,ci_low,log_rank_stat,labels,fig] = runKMCrossValidation(features,event,eventTime,opts)
%RUNKMCROSSVALIDATION Runs a Kaplan-Meier cross-validation as suggested here:
%Simon RM et al, 2011 (doi:10.1093/bib/bbr001)

if nargin<4
    opts=[];
end

percentile=getParamVal(opts,'percentile',50);
percentTest=getParamVal(opts,'percentageTest',30);
print=getParamVal(opts,'print',true);
plot=getParamVal(opts,'plot',true);
title=getParamVal(opts,'title','');
plotTrain=getParamVal(opts,'plotTrain',false);

numCases=length(event);
numTestCases=round(numCases*percentTest/100);
if numTestCases==0
    numTestCases=1;
end

fullList=1:numCases;
labels=nan(1,numCases);

i=1;
j=1;
while i<=numCases
    
    lim=i+numTestCases-1;
    if lim>numCases
        lim=numCases;
    end
    idxTest=i:lim;
    idxTrain=fullList(~ismember(fullList,idxTest));
    
    [beta,idxTopFeats,risk]=trainCoxLassoModel(features(idxTrain,:),event(idxTrain),eventTime(idxTrain));
    
    threshold=prctile(risk,percentile);
    
    if plotTrain
        rs_test = features(idxTrain,idxTopFeats)*beta;
        labels_pred=logical(rs_test>threshold);
        
        opts.title=[title ' - KM Train. It:' num2str(j)];
        runKMAnalysis(event(idxTrain),eventTime(idxTrain),labels_pred,opts);
    end
    
    riskTest = features(idxTest,idxTopFeats)*beta;
    labels(idxTest)=riskTest>threshold;
    
    i=i+numTestCases;
    j=j+1;
end
labels=logical(labels);

%% Plotting & Printing


groupvar=cell(length(labels),1);
groupvar(labels)={'high risk'};
groupvar(~labels)={'low risk'};


opts.title=title;
opts.plot=plot;
%opts.timeMax=60;
[pval,stats,fig] = runKMAnalysis(event,eventTime,groupvar,opts);

if ~isempty(pval)
    hr=stats.HR_logrank;
    ci_low=stats.HR_95_CI_logrank(1);
    ci_up=stats.HR_95_CI_logrank(2);
    log_rank_stat=stats.Chi2_MC;
    result=sprintf('%s: p-val = %.4f, HR = %.4f (%.4f - %.4f)',title,pval,hr,ci_low,ci_up);
    
    if pval<0.05 && hr>1
        result=sprintf('%s *\n',result);        
    else
        result=sprintf('%s\n',result);
    end    
    
else
    result=sprintf('%s: Error (empty p-value)\n',title);
end

if print
    fprintf(result);
end

end

