function showOverlay(I,M,color,alpha)

if nargin<3
    color=[0 1 1];
end

if nargin<4
    alpha=.3; 
end


if size(M,3)>1
    M=rgb2gray(M);
end

imshow(I); alphamask(logical(M),color,alpha);
end