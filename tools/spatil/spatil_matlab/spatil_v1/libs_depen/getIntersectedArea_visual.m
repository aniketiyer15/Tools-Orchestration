function [ feat,featDescription ] = getIntersectedArea_visual( lympMembers,lympNodes,nonLympMembers,nonLympNodes,I,lympCentroids,nonLympCentroids)
%EXTRACTINTERSECTEDAREA Summary of this function goes here
%   Detailed explanation goes here
n=3;
figure; imshow(I); hold on
title('intersected area: lymp(green) non-lymp(red)')
[lympClusterCent,lymPolygons]=getClusterCentroids(lympMembers,lympNodes);
[nonLympClusterCent,nonLymPolygons]=getClusterCentroids(nonLympMembers,nonLympNodes);

scatter(lympCentroids(:,1),lympCentroids(:,2),'g','LineWidth',1.5)
% For plotting non-Lymphocytes
scatter(nonLympCentroids(:,1),nonLympCentroids(:,2),'*','r','LineWidth',0.1)

cent=[lympClusterCent;nonLympClusterCent];
polyg=[lymPolygons nonLymPolygons];
d=squareform(pdist(cent));
d(d==0)=Inf;

numClust=length(cent);
intersectedArea=0;

if ~isempty(d)
    for i=1:numClust
        for j=1:n
            [~,ind]=min(d(i,:));
            d(i,ind)=Inf;
            pol1=polyg{i};
            [xp1,yp1]=poly2cw(pol1(:,1),pol1(:,2));
            %plot(pol1(:,1),pol1(:,2),'g','LineWidth',2);
            hold on;
            pol2=polyg{ind};
            [xp2,yp2]=poly2cw(pol2(:,1),pol2(:,2));
            plot(pol2(:,1),pol2(:,2),'y','LineWidth',2);
            
            [xi, yi] = polybool('intersection',xp1,yp1,xp2,yp2);
            intersectedArea=intersectedArea+polyarea(xi,yi);
            %disp(intersectedArea);
        end
    end
end


feat=intersectedArea/2;
featDescription={'intersectedArea'};

end