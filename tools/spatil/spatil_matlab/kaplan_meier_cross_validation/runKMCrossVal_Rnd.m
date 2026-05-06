function [pval,hr,ci_up,ci_low,log_rank_stat,groupvar,fig] = runKMCrossVal_Rnd(features,event,eventTime,opts)
%RUNKMCROSSVALIDATION Runs a Kaplan-Meier cross-validation as suggested here:
%Simon RM et al, 2011 (doi:10.1093/bib/bbr001)

if nargin<4
    opts=[];
end

% if nargin<5
%     features_2=[];
% end

percentile=getParamVal(opts,'percentile',50);
percentTest=getParamVal(opts,'percentageTest',30);
print=getParamVal(opts,'print',true);
%plotTrain=getParamVal(opts,'plotTrain',false);
numIter=getParamVal(opts,'numIter',500);
title=getParamVal(opts,'title','');

optsKM.plot=getParamVal(opts,'plot',true);
if isfield(opts,'timeMax')
    optsKM.timeMax=opts.timeMax;
end

numCases=length(event);
numTestCases=round(numCases*percentTest/100);
if numTestCases==0
    numTestCases=1;
end


labels=cell(numCases,1);

for i=1:numIter
    
    list=randperm(numCases);
    idxTest=list(1:numTestCases);
    idxTrain=list(numTestCases+1:numCases);
    
    [beta,idxTopFeats,risk]=trainCoxLassoModel(features(idxTrain,:),event(idxTrain),eventTime(idxTrain));
    riskTest = features(idxTest,idxTopFeats)*beta;
    
    %if plotTrain
    %    rs_test = features(idxTrain,idxTopFeats)*beta;
    %    labels_pred=logical(rs_test>threshold);
    %    opts.title=[title ' - KM Train. It:' num2str(i)];
    %    runKMAnalysis(event(idxTrain),eventTime(idxTrain),labels_pred,opts);
    %end
    
%     if ~isempty(features_2)
%         [beta_2,idxTopFeats_2,risk_2]=trainCoxLassoModel(features_2(idxTrain,:),event(idxTrain),eventTime(idxTrain));
%         riskTest_2=features_2(idxTest,idxTopFeats_2)*beta_2;
%         
%         risk=risk+risk_2;
%         riskTest=riskTest+riskTest_2;
%     end
    
    threshold=prctile(risk,percentile);
    
    for j=1:numTestCases
        labels{idxTest(j)}=[labels{idxTest(j)},(riskTest(j)<=threshold)+1]; % 2=low,1=high
    end
    
end


%% Assigning predicted labels

groupvar=cell(length(numCases),1);
for i=1:numCases    
    if mode(labels{i})==2
        groupvar{i}='low risk';
    else
       groupvar{i}='high risk';
    end
end


%% Plotting & Printing

[pval,stats,fig] = runKMAnalysis(event,eventTime,groupvar,optsKM);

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

