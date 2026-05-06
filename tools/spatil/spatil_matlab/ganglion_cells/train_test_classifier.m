clear;clc;
warning off;


useFilteredSet=false;

balanceDataset=false;
numTopFeat=5;
numIterations=100;
percTrain=70;

classifiers=12; %[1:9,12:14];
featSelectors=7;%1:7;

%% Classification %%

if useFilteredSet
    data=load('data/D.mat');
    D=data.D;
else
    data=load('data/ganglion_cells.mat');

    D1=[data.nucFeats(data.nucLabels==1,:) data.nucLabels(data.nucLabels==1)];
    D0=[data.nucFeats(data.nucLabels==0,:) data.nucLabels(data.nucLabels==0)];

    nPosClass=size(D1,1);
    nNegClass=size(D0,1);

    ind=randsample(nNegClass,nPosClass*5,false);

    D0=D0(ind,:);
    D=[D1;D0];
end




for cl=classifiers
    for fs=featSelectors
        runCrossValidation(D,numIterations,percTrain,cl,fs,numTopFeat,sprintf('%d / %d',cl,fs),balanceDataset);
    end
end