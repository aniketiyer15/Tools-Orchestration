function list=sortElementsByPCA(feature_matrix,plot)

if nargin<2
    plot=false;
end

feature_matrix=findFaultyValues(feature_matrix);

if size(feature_matrix,1)==1
    list=1;
else
    [~,components] = pca(feature_matrix);
    
    % Plotting the KDE map
    if plot
        figure;
        scatter_kde(components(:,1),components(:,2),'filled','MarkerSize', 15)
        colorbar
        xlabel('1st Principal Component')
        ylabel('2nd Principal Component')
    end
    
    % Kernel Density Estimation
    
    numComp=size(components,2);
    if numComp>1
        density_list = ksdensity([components(:,1),components(:,2)],...
            [components(:,1),components(:,2)]);
    elseif numComp==1
        density_list = ksdensity(components,components);
    else
        density_list=1;
    end
    
    % Sorting the density values from the highest to the lowest
    [~, list] = sort(density_list, 'descend');
end
end