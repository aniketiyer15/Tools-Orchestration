function drawNucContours( I, mask, color, thickness,asFig)
%DRAWNUCCONTOURS Summary of this function goes here
%   Detailed explanation goes here

if nargin<3
    color='c';
end

if nargin<4
    thickness=3;
end

if nargin<5
    asFig=false;
end

BW=im2bw(logical(mask),.05);

%---This is for erosion---%
%se = strel('disk',3);
%BW=imerode(BW,se);
%-------------------------%


%BW_filled = imfill(BW,'holes');
boundaries = bwboundaries(BW);
numNuc = size(boundaries,1);
%boundaries=imdilate(boundaries,ones(3,3));

if asFig
    imshow(I);
    hold on;
end


for k=1:numNuc
    b = boundaries{k};

    if asFig
        plot(b(:,2),b(:,1),'LineWidth',thickness,'color',color);
    else
        n=size(b,1);
        for i=1:n
            x=b(i,1);
            y=b(i,2);
            I(x,y,:)=0;
            I(x,y,2)=255;
        end
    end
end

if asFig
    hold off;
else
    imshow(I);
end


end

