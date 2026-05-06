function [result,score] = getClassificationScore(training,testing,method)
%GETCLASSIFICATIONSCORE Summary of this function goes here
%   Detailed explanation goes here

%opts = struct('Optimizer','bayesopt','ShowPlots',false,'AcquisitionFunctionName','expected-improvement-plus');%,'MaxObjectiveEvaluations',30,'UseParallel',true);
result=[];

switch method
    case 1
        % SVM model (Matlab) - linear kernel
        model = fitcsvm(training(:,1:end-1),training(:,end));
        [result,~,score] = predict(model,testing(:,1:end-1));
        score(:,2)=[];
    case 2
        % SVM model (Matlab) - gaussian kernel
        model = fitcsvm(training(:,1:end-1),training(:,end),'KernelFunction','gaussian');
        [result,~,score] = predict(model,testing(:,1:end-1));
        score(:,2)=[];
    case 3
        % SVM model (Matlab) - polynomial kernel
        model = fitcsvm(training(:,1:end-1),training(:,end),'KernelFunction','polynomial');
        [result,~,score] = predict(model,testing(:,1:end-1));
        score(:,2)=[];
    case 4
        % SVM model (Matlab) - rbf kernel
        model = fitcsvm(training(:,1:end-1),training(:,end),'KernelFunction','rbf');
        [result,~,score] = predict(model,testing(:,1:end-1));
        score(:,2)=[];
    case 5
        % libSVM - linear kernel
        svmModel=svmtrain(training(:,end),training(:,1:end-1),'-t 0 -q');
        [result,~,score]=svmpredict(testing(:,end),testing(:,1:end-1), svmModel, '-q');
    case 6
        % libSVM - polynomial kernel
        svmModel=svmtrain(training(:,end),training(:,1:end-1),'-t 1 -q');
        [result,~,score]=svmpredict(testing(:,end),testing(:,1:end-1), svmModel, '-q');
    case 7
        % libSVM - radial kernel (exp(-gamma*|u-v|^2))
        svmModel=svmtrain(training(:,end),training(:,1:end-1),'-t 2 -q');
        [result,~,score]=svmpredict(testing(:,end),testing(:,1:end-1), svmModel, '-q');
    case 8
        % libSVM - sigmoid kernel (tanh(gamma*u'*v + coef0))
        svmModel=svmtrain(training(:,end),training(:,1:end-1),'-t 3 -q');
        [result,~,score]=svmpredict(testing(:,end),testing(:,1:end-1), svmModel, '-q');
    case 9
        % Random forest
        rfModel = TreeBagger(50,training(:,1:end-1),training(:,end),'OOBPrediction','On','Method','classification');
        [Yfit,~,score] = predict(rfModel,testing(:,1:end-1));
        result=str2num(cell2mat(Yfit));
        score(:,2)=[];
    %case 10
        % Adaboost (Matlab)
        %model = fitensemble(training(:,1:end-1),training(:,end),'AdaBoostM1',20,'Tree','LearnRate',0.01);
        %[result,score] = predict(model,testing(:,1:end-1));
        %score(:,2)=[];
        %result=[];
        %score=[];
    %case 11
        % Adaboost (Alt)
        %training(training(:,end)==0,end)=-1;
        %testing(testing(:,end)==0,end)=-1;
        %[~,adbModel]=adaboost('train',training(:,1:end-1),training(:,end),20);
        %result=adaboost('apply',testing(:,1:end-1),adbModel);
        %result=[];
        %score=[];
    case 12
        %  LDA (Matlab)
        try
            model = fitcdiscr(training(:,1:end-1),training(:,end),'DiscrimType','linear');
        catch er
            model = fitcdiscr(training(:,1:end-1),training(:,end),'DiscrimType','pseudoLinear');
        end
        
        [result,~,score] = predict(model,testing(:,1:end-1));
        score(:,2)=[];
    case 13
        % QDA (Matlab)
        try
            model = fitcdiscr(training(:,1:end-1),training(:,end),'DiscrimType','quadratic');
        catch er
            model = fitcdiscr(training(:,1:end-1),training(:,end),'DiscrimType','pseudoQuadratic');
        end            
        [result,~,score] = predict(model,testing(:,1:end-1));
        score(:,2)=[];
    case 14
        % Logistic regression
        model = fitclinear(training(:,1:end-1),training(:,end));
        result = predict(model,testing(:,1:end-1));
        score=[];
        
%     case 14
%         %  LDA pseudolinear (Matlab)
%         model = fitcdiscr(training(:,1:end-1),training(:,end),'DiscrimType','pseudoLinear');
%         [result,~,score] = predict(model,testing(:,1:end-1));
%         score(:,2)=[];
%     case 15
%         % QDA pseudoquadratic (Matlab)
%         model = fitcdiscr(training(:,1:end-1),training(:,end),'DiscrimType','pseudoQuadratic');
%         [result,~,score] = predict(model,testing(:,1:end-1));
%         score(:,2)=[];
%     case 16
%         % QDA (Alternative)
%         [~,stats]=QDA(training(:,1:end-1),testing(:,1:end-1),training(:,end),testing(:,end));
%         result=stats.decision;
%         score=stats.prediction;
%     case 17
%         % SVM model (Matlab) - linear kernel - optimized
%         model = fitcsvm(training(:,1:end-1),training(:,end),'KernelFunction','linear','OptimizeHyperparameters','auto','HyperparameterOptimizationOptions',opts);
%         [result,~,score] = predict(model,testing(:,1:end-1));
%         score(:,2)=[];
%     case 18
%         % SVM model (Matlab) - polynomial kernel - optimized
%         model = fitcsvm(training(:,1:end-1),training(:,end),'KernelFunction','polynomial','OptimizeHyperparameters','auto','HyperparameterOptimizationOptions',opts);
%         [result,~,score] = predict(model,testing(:,1:end-1));
%         score(:,2)=[];
%     case 19
%         % SVM model (Matlab) - rbf kernel - optimized
%         model = fitcsvm(training(:,1:end-1),training(:,end),'KernelFunction','rbf','OptimizeHyperparameters','auto','HyperparameterOptimizationOptions',opts);
%         [result,~,score] = predict(model,testing(:,1:end-1));
%         score(:,2)=[];
                case 20
                    % Gradient Boosting Boosed Trees GBBT()
                    opts = [];
                    opts.loss = 'exploss'; % can be logloss or exploss
                    opts.shrinkageFactor = 0.1;
                    opts.subsamplingFactor = 0.5;
                    opts.maxTreeDepth = uint32(2);  % this was the default before customization
                    opts.randSeed = uint32(rand()*1000);
                    opts.mtry = uint32(ceil(sqrt(size(training(:,1:end-1),2))));
                    numIters = uint32(1000);
                    featureM_label_GBBT = training(:,end);
                    featureM_label_GBBT(~featureM_label_GBBT) = -1;
        
                    model_GBBT = SQBMatrixTrain(single(training(:,1:end-1)), featureM_label_GBBT, numIters, opts);
                    score = SQBMatrixPredict(model_GBBT, single(testing(:,1:end-1)));
                    result=score;
                    result(result>0) = 1;
                    result(result<=0) = 0;
end

end

