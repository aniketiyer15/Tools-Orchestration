function [acc,auc,prec,rec,fmeas,spec,result] = getClassificationResults( training,testing,method )
%RUNCLASSIFICATIONMETHOD Summary of this function goes here
%   Detailed explanation goes here

acc=[]; 
auc=[]; 
prec=[];
rec=[]; 
fmeas=[];
spec=[];
result=[];

try
    [result,score]=getClassificationScore(training,testing,method);
    
    if ~isempty(result)
        [acc,prec,rec,fmeas,spec] = getClassificationPerformanceMetrics( result,testing(:,end) );
    end
    
    if ~isempty(score)
        [~,~,~,auc] = perfcurve(testing(:,end),score,1); 
%        [X,Y,~,auc,opt] = perfcurve(testing(:,end),score,1); 
%         plot(X,Y,'LineWidth',2);
%         hold on;
%         xlabel('False positive rate','FontSize',12);
%         ylabel('True positive rate','FontSize',12);
%         %plot(opt(1),opt(2),'o','MarkerSize',6,'MarkerEdgeColor',[0 0.4470 0.7410],'MarkerFaceColor',[0 0.4470 0.7410])
%         fplot(@(x) x,[0 1],'k--');
%         ax = gca;
%         ax.XTick = 0:0.2:1;
%         ax.YTick = 0:0.2:1;
%         txt=sprintf('AUC = %.2f',auc);
%         text(.7,.25,txt,'FontSize',12);
%         %set(gcf,'units','points','position',[50,50,300,300])
%         hold off;
        
    end
catch ME
    %fprintf('>>>>> Exception: %s\n ',ME.message);    
end

end

