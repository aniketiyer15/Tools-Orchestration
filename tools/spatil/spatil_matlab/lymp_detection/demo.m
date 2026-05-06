clear;clc;

dataFolder='D:\Data\German\Dropbox\histopat\app\tils_prognosis\lymph_detection_model\lymp_detection_demo\data\';

files=dir([dataFolder 'img/*.png' ]);
numFiles=length(files);


%% Feature extraction

features=[];
labels=[];

for i=1:numFiles
    
    image=imread([dataFolder 'img/' files(i).name]);
    mask=imread([dataFolder 'annot/' replace(files(i).name,'.png','_mask.png')]);
    
    binaryMask=logical(mask(:,:,1));
    
    %% Extracting basic color and shape features
    regionProperties = regionprops(binaryMask,rgb2gray(image),'Centroid','Area',...
        'BoundingBox','Eccentricity','EquivDiameter','Image',...
        'MajorAxisLength','MaxIntensity','MeanIntensity','MinIntensity',...
        'MinorAxisLength','Orientation','PixelValues');
    
    ratioAxes=[regionProperties.MajorAxisLength]./[regionProperties.MinorAxisLength];
    
    %% Extracting additional color and texture features
    centroids = cat(1, regionProperties.Centroid);
    
    medRed=[];
    medGreen=[];
    medBlue=[];
    medIntensity=[];
    harFeat=[];
    edgeMedIntensity=[];
    
    nucleiNum=size(regionProperties,1);
    for j=1:nucleiNum
        nucleus=regionProperties(j);
        bbox = nucleus.BoundingBox;
        bbox = [round(bbox(1)) round(bbox(2)) (bbox(3) - 1) (bbox(4) - 1)];
        roi = image(bbox(2) : bbox(2) + bbox(4), bbox(1) : bbox(1) + bbox(3), :);
        per = bwperim(nucleus.Image);
        
        gray=rgb2gray(roi);
        R=roi(:,:,1);
        G=roi(:,:,2);
        B=roi(:,:,3);
        
        R=R(nucleus.Image == 1);
        G=G(nucleus.Image == 1);
        B=B(nucleus.Image == 1);
        grayPix=gray(nucleus.Image == 1);
        perPix=gray(per==1);
        
        % Other color features:
        medRed = [medRed;median(double(R))];
        medGreen = [medGreen;median(double(G))];
        medBlue = [medBlue;median(double(B))];
        medIntensity=[medIntensity;median(double(grayPix))];
        edgeMedIntensity=[edgeMedIntensity;median(double(perPix))];
        
        % Texture features (Haralick)
        glcm = graycomatrix(gray);
        harFeat=[harFeat;haralickTextureFeatures(glcm)'];
        
        % Capturing the nuclei label (1=lymphocyte, 0=non-lymphocyte)
        labels=[labels;...
            mask(round(nucleus.Centroid(2)),round(nucleus.Centroid(1)),2)~=255];
        
    end
    
    % Visualizing
    %drawNucleiCentroidsByClass(image,centroids,labels)
    
    %% Compiling features
    features = [features;
        [[regionProperties.Area]',...
        [regionProperties.Eccentricity]', ...
        [regionProperties.EquivDiameter]',...
        [regionProperties.Orientation]',...
        ratioAxes',...
        medRed,...
        medGreen,...
        medBlue,...
        medIntensity,...
        double([regionProperties.MeanIntensity]'),...
        double([regionProperties.MinIntensity]'),...
        double([regionProperties.MaxIntensity]'),...
        edgeMedIntensity,...
        %harFeat
        ]];
        
end

%% Model training

model = fitcsvm(features,labels);

%% Testing the model (training dataset)

prediction = predict(model,features);
ground_truth=labels;

TP=sum(prediction==1&ground_truth==1);
FP=sum(prediction==1&ground_truth==0);
TN=sum(prediction==0&ground_truth==0);
FN=sum(prediction==0&ground_truth==1);

acc=(TP+TN)/(TP+TN+FP+FN);
prec=TP/(TP+FP);
rec=TP/(TP+FN);
fmeas=2*prec*rec/(prec+rec);
spec=TN/(TN+FP);



