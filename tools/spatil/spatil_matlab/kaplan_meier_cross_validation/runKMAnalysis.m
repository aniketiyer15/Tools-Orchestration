function [pval,stats,fig] = runKMAnalysis(events,times,labels,opts)
%RUNKMANALYSIS Summary of this function goes here
%   Detailed explanation goes here

if nargin<4
    opts=[];
end

optionsKM.NoPlot = ~getParamVal(opts,'plot',true);
optionsKM.NoRiskTable = ~getParamVal(opts,'riskTable',true);
optionsKM.Title = getParamVal(opts,'title','');
optionsKM.legend = getParamVal(opts,'legend',true);
optionsKM.Print = getParamVal(opts,'print',false);
optionsKM.TimeUnit = getParamVal(opts,'timeUnit','Months');

classes=unique(labels);

if length(classes)==3
    %colors=[188 60 41;239 192 0;0 115 194];
    colors=[239 192 0;188 60 41;0 115 194];
    optionsKM.LineColor=colors/255;
end

if isfield(opts,'timeMax')
    optionsKM.TimeMax=opts.timeMax;
end

optionsKM.CensorInRT=true;


[pval,fig,stats]=MatSurv(times,events,labels,optionsKM);
end