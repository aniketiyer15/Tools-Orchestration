clear;clc;
warning off;


balanceDataset=false;

numIterations=500;
trainPercent=70;

topFeatInd=[1,2,3,8,37];

%% Classification %%



data=load('data/ganglion_cells.mat');

D1=[data.nucFeats(data.nucLabels==1,:) data.nucLabels(data.nucLabels==1)];
D0=[data.nucFeats(data.nucLabels==0,:) data.nucLabels(data.nucLabels==0)];

nPosClass=size(D1,1);
nNegClass=size(D0,1);

ind=randsample(nNegClass,nPosClass*5,false);

D0=D0(ind,:);
D=[D1;D0];

D=D(:,[topFeatInd,end]);


numItems=size(D,1);

listX=[];
listY=[];
listAUC=[];

%listOptCut=[];
listSpec=[];
listSens=[];
listAcc=[];

for i=1:numIterations



    randInd=randperm(numItems);
    numTrainSamples=round(numItems*(trainPercent/100));

    training=D(randInd(1:numTrainSamples),:);
    testing=D(randInd(numTrainSamples+1:end),:);

    [~,score]=getClassificationScore(training,testing,12);

    [X,Y,~,auc] = perfcurve(testing(:,end),score,1);
    %plot(X,Y,'LineWidth',2,'color',[185/255 185/255 236/255]);
    %hold on;


    pred=score>.1;
    [acc,~,sens,~,spec ] = getClassificationPerformanceMetrics(pred,testing(:,end));

    
    listSens=[listSens;sens];
    listSpec=[listSens;spec];
    listAcc=[listAcc;acc];
    listX=[listX;X'];
    listY=[listY;Y'];
    listAUC=[listAUC; auc];

end

mean(listSens)
mean(listSpec)



plot(mean(listX),mean(listY),'-','LineWidth',1,'color','b');

xlabel('False Positive Rate');   %%label on x axis
ylabel('True Positive Rate'); %%label on y axistitle('ROC for Mean Path Length'); %%title of graph

ax = gca;
ax.XTick = 0:0.2:1;
ax.YTick = 0:0.2:1;

title('Receiver operating characteristic curve');

%set(gca,'color',[229/255 229/255 229/255])


plot([0:0.2:1],[0:0.2:1],'--','color','r')

legend(sprintf('Mean ROC (AUC = %.3f %c %.3f)',mean(listAUC),char(177),std(listAUC)),'Random guess','Location','SE');








