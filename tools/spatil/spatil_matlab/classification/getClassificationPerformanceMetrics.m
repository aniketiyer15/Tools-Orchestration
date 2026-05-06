function [ acc,prec,rec,fmeas,spec ] = getClassificationPerformanceMetrics( prediction,ground_truth )
%GETCLASSIFICATIONPERFORMANCEMETRICS Summary of this function goes here
%   Detailed explanation goes here

%coincidence=sum(prediction&ground_truth);
TP=sum(prediction==1&ground_truth==1);
FP=sum(prediction==1&ground_truth==0);
TN=sum(prediction==0&ground_truth==0);
FN=sum(prediction==0&ground_truth==1);

acc=(TP+TN)/(TP+TN+FP+FN);
prec=TP/(TP+FP);
rec=TP/(TP+FN);
fmeas=2*prec*rec/(prec+rec);
spec=TN/(TN+FP);


end

