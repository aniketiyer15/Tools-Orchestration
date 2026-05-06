function [labels_pred,rs_test,pval,stats,fig]=applyLassoModel(data,events,times,....
    beta_Lasso,threshold,idx_top_feats,plot,title,timeMax)
%APPLYLASSOMODEL Performs a survival analysis using the provided data,
%event status (1=event)

if nargin==9
    opts.timeMax=timeMax;
end

rs_test = data(:,idx_top_feats)*beta_Lasso;

%labels_pred1=logical(rs_test>threshold);

labels_pred=cell(length(rs_test),1);
labels_pred(:) = {'low'};
labels_pred(rs_test>threshold) = {'high'};


opts.plot=plot;
opts.title=title;
opts.riskTable=true;
[pval,stats,fig] = runKMAnalysis(events,times,labels_pred,opts);

end


% if strcmp(timeUnits,'days')
%     xtep=365;
% elseif strcmp(timeUnits,'months')
%     xtep=12;
% elseif strcmp(timeUnits,'years')
%     xtep=1;
% end
%maxYears=10;
%timeMax=xtep*maxYears;

%[pval,fg,stats]=MatSurv(event_time,event_status,groupvar,'Xstep',xtep,'Title',lbl,optionsKM,...
%    'TimeMax',timeMax,'Xlabel',['Time (' timeUnits ')' ]);

%[pval,fg,stats]=MatSurv(event_time,event_status,groupvar,'Title',title,optionsKM);

%idxSurvivalUsable=~((event_time==0)| isnan(event_time)|(event_time>120));
%MatSurv(event_time(idxSurvivalUsable), event(idxSurvivalUsable),...
%    groupvar(idxSurvivalUsable),'Xstep',10,'Title',lbl,optionsKM,'TimeMax',timeMax);


