function runCrossValidation( D, numIterations, trainPercent, classifierId,featSelectionId,numTopFeat, title, balanceDataset )
%RUNNXVALIDATION Summary of this function goes here
%   Detailed explanation goes here


if nargin<8
    balanceDataset=false;
end



numItems=size(D,1);
numTrainSamples=round(numItems*(trainPercent/100));

accList=[];
fmeasList=[];
precList=[];
recList=[];
specList=[];
aucList=[];


topft=[];

for it=1:numIterations

    % Splitting into train/test

    randInd=randperm(numItems);

    training=D(randInd(1:numTrainSamples),:);
    testing=D(randInd(numTrainSamples+1:end),:);

    % Balancing training set

    if balanceDataset
        posSamplesTrain=training(training(:,end)==1,:);
        negSamplesTrain=training(training(:,end)==0,:);

        minVal=min([size(posSamplesTrain,1),size(negSamplesTrain,1)]);

        if minVal/numTrainSamples<.4
            training=[posSamplesTrain(1:minVal,:);negSamplesTrain(1:minVal,:)];
        end
    end

    %  Feature selection
    
    if ~isempty(featSelectionId)
         topInd=getTopFeatures(training(:,1:end-1),training(:,end),featSelectionId,numTopFeat);
         %disp(topInd);
         topft=[topft;topInd];
         training=training(:,[topInd,end]);
         testing=testing(:,[topInd,end]);
    end

    % Running classification


    [acc,auc,prec,rec,fmeas,spec,~] = getClassificationResults( training,testing,classifierId );

    accList=[accList;acc];
    fmeasList=[fmeasList;fmeas];
    precList=[precList;prec];
    recList=[recList;rec];
    specList=[specList;spec];
    aucList=[aucList;auc];

end

fprintf('%s: acc=%.2f (%.2f), auc=%.2f (%.2f), fmeas=%.2f (%.2f), prec=%.2f (%.2f), rec=%.2f (%.2f), spec=%.2f (%.2f)\n',...
    title,...
    nanmean(accList),...
    nanstd(accList),...
    nanmean(aucList),...
    nanstd(aucList),...
    nanmean(fmeasList),...
    nanstd(fmeasList),...
    nanmean(precList),...
    nanstd(precList),...
    nanmean(recList),...
    nanstd(recList),...
    nanmean(specList),...
    nanstd(specList)...
    );




%% Leave-one-out

%   acc=[];
%   for i=1:num
%      training=D;
%      training(i,:)=[];
%      testing=D(i,:);
%
%      acc=[acc;getClassificationAcc(training,testing,method)];
%   end
%
%   fprintf('mean acc = %.2f +/- %.2f\n ',mean(acc),std(acc));

%% Random splitting

%totAcc=0;
%  acc=[];
%
% for i=1:numIterations
%
%     [training,ind]=datasample(D,n,'Replace',false);
%     testing=D;
%     testing(ind,:)=[];
%
%     %totAcc=totAcc+getClassificationAcc(training,testing,method);
%     acc=[acc;getClassificationAcc(training,testing,method)];
%  end
%
%  fprintf('mean acc = %.2f +/- %.2f\n ',mean(acc),std(acc));


end