clear;clc;

%% User params

rng('default');

numTopFeat=5;
trainPercent=70;
featSelectionId=7;

threshold=.1;

folder='D:\Data\ganglion_cells\';

test_img='2012_0625_104146_003';

%% Processing data

data=load('data/ganglion_cells.mat');

D1=[data.nucFeats(data.nucLabels==1,:) data.nucLabels(data.nucLabels==1)];
D0=[data.nucFeats(data.nucLabels==0,:) data.nucLabels(data.nucLabels==0)];

nPosClass=size(D1,1);
nNegClass=size(D0,1);

ind=randsample(nNegClass,nPosClass*5,false);

D0=D0(ind,:);
D=[D1;D0];


%% Splitting into train/test

numItems=size(D,1);
numTrainSamples=round(numItems*(trainPercent/100));

randInd=randperm(numItems);

training=D(randInd(1:numTrainSamples),:);
testing=D(randInd(numTrainSamples+1:end),:);

%% Finding top features

%topInd=getTopFeatures(training(:,1:end-1),training(:,end),featSelectionId,numTopFeat);
topInd=[1,2,3,8,37];

training=training(:,[topInd,end]);
testing=testing(:,[topInd,end]);



%% Training the classifier and assessing performance

model = fitcdiscr(training(:,1:end-1),training(:,end),'DiscrimType','linear');

[~,~,score] = predict(model,testing(:,1:end-1));
score(:,2)=[];

[~,~,~,auc] = perfcurve(testing(:,end),score,1);

pred=score>.1;
[acc,prec,rec,fmeas,spec] = getClassificationPerformanceMetrics(pred,testing(:,end) );

%% Applying the model to a patch


I=imread([folder 'img/' test_img '.JPG']);
M=imread([folder 'masks/nuc_seg/' test_img '_mask.png']);

[nucCentroids,nucFeatures] = getNucLocalFeatures(I,M);

[~,~,score] = predict(model,nucFeatures(:,topInd));
score(:,2)=[];

prediction=score>.1;

figure;imshow(I);
hold on;
plotBorders(M,nucCentroids,prediction,3,{'b','g'});
hold off;
%saveFigure(gcf,[outfolder 'fig2_1.png']);


function plotBorders(M,nucCentroids,prediction,thickness,colors)

boundaries = bwboundaries(M);
numNuc = size(boundaries,1);

for k=1:numNuc
    b = boundaries{k};
    in = inpolygon(nucCentroids(:,2),nucCentroids(:,1),b(:,1),b(:,2));
    
    idx=find(in==1);

    if ~isempty(idx)
        if prediction(idx)==1
            color=colors{1};
        else
            color=colors{2};
        end
        
        plot(b(:,2),b(:,1),'LineWidth',thickness,'color',color);
    end
    
end

end






    

