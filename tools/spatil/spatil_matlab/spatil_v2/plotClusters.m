function plotClusters(image,coords,M,args)

if nargin<4
    args=[];
end

%% Processing args

printGroupId=getParamVal(args,'printGroupId',false);
printCenter=getParamVal(args,'printCenter',false);
fillAlpha=getParamVal(args,'fillAlpha',.25);
lineWidth=getParamVal(args,'lineWidth',2);
lineAlpha=getParamVal(args,'lineAlpha',.5);
useBlackLine=getParamVal(args,'useBlackLine',true);
plotPoints=getParamVal(args,'plotPoints',false);
plotDelaunay=getParamVal(args,'plotDelaunay',false);
plotVoronoi=getParamVal(args,'plotVoronoi',false);
plotCenterGrouping=getParamVal(args,'plotCenterGrouping',false);

colors=getParamVal(args,'colors',{'g','b','r','y','c','m','w'});

%colors={'b','g','r','y','c','m','w'};
%colors={'g','b','r','y','c','m','w'};
%colors={'g','r','c','y','b','m','w'};
%colors={'g','b'};
%%

numGroups=length(coords);

imshow(image);
hold on;
for k = 1:numGroups
    
    %matrix=M{k};
    clusters=M{k};
    nodes=coords{k};
    
    %[~,~,clusters] = networkComponents(matrix);
    %clusters(cellfun(@length,clusters)<=2)=[];
    
    numClusters=length(clusters);
    
    cent=[];
    
    for i = 1:numClusters
        member = clusters{i};        
        
        col = nodes(member,1);
        row = nodes(member,2);
        
        if length(col)>2
            pol = convhull(col,row);
            %[pol,a] = convhull(col,row);
            
            %if a>30000
            x=col(pol);
            y=row(pol);
            cent=[cent;[mean(x) mean(y)]];
            
            s=plot(x,y,colors{k},'LineWidth',lineWidth);
            s.Color(4)=lineAlpha;
            
            if fillAlpha>0
                f=fill(x,y,colors{k},'LineStyle','none');
                set(f,'facealpha',fillAlpha)
            end
            
            if useBlackLine
                plot(x,y,'k','LineWidth',1);
            end
            %end
        end
        
        
    end
    
    if ~isempty(cent)
        if printGroupId
            text(cent(:,1),cent(:,2),num2str(k),'Color','black','FontSize',20);
        end
        
        if printCenter
            scatter(cent(:,1),cent(:,2),100,[colors{k} 'o'],'filled');
        end
        
        if plotPoints
            scatter(nodes(:,1),nodes(:,2),100,[colors{k+1} 'o'],'filled');
        end
        
        if plotDelaunay
            DT=delaunay(cent(:,1),cent(:,2));
            triplot(DT,cent(:,1),cent(:,2),'c-','LineWidth',3);
        end
        
        if plotVoronoi
            [vx,vy]=voronoi(cent(:,1),cent(:,2));
            plot(cent(:,1),cent(:,2),'g*',vx,vy,'g-','LineWidth',5);
        end
        
        
        if plotCenterGrouping
            
            vect=getSumNodeWeightsThreshold( cent,'euclidean',.0005);
            vect=normalizeVector(vect);
            
            for i=1:size(cent,1)
                hsl=getColorHeatMap(vect(i));
                rgb=hsl2rgb(hsl);
                plot(cent(i,1),cent(i,2),'or',...
                    'MarkerSize',15,...
                    'MarkerEdgeColor',[0,0,0],...
                    'MarkerFaceColor',[rgb(1,1,1),rgb(1,1,2),rgb(1,1,3)]);%,...
                %text(nucleiCentroids(i,1),nucleiCentroids(i,2), sprintf('%d',i), 'Color', 'b')
            end
        end        
    end
end
hold off;

end

function val=getParamVal(args,name,default)
if ~isfield(args,name)
    val=default;
else
    val=args.(name);
end
end