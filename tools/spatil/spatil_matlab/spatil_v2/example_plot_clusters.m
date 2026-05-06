alpha=.27;
r=.185;

I=ones(2000,2000);

coords={
    [
    10,100;
    100,300;
    300,200;
    20,1000;
    200,1100;
    10,1200;
    1000,1500;
    1010,1550;
    1100,1200;
    1500,1600;
    ],
    [
    1100,1000;
    1600,1200;
    1300,1400;
    1250,1500;
    ]};

%drawNucleiCentroidsByClass(I,coords{2})
numGroups=length(coords);

M=cell(numGroups,1);
for i=1:numGroups
    [~,~,~,~,groupMatrix] = construct_nodesCluster(struct('centroid_r',coords{i}(:,2)','centroid_c',coords{i}(:,1)'), alpha, r);
    M{i}=groupMatrix;
end

args.fillAlpha=.3;
args.lineWidth=4;
args.lineAlpha=.7;
args.useBlackLine=true;

plotClusters(I,coords,M,args);
