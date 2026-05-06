function I = readPatchFromWSI(imgFile,x,y,w,h,ind)
%READPATCHFROMWSI Summary of this function goes here
%   Detailed explanation goes here

if nargin<6
    info=imfinfo(imgFile);
    [~,ind]=max(cat(1,info.Height));
end

I=imread(imgFile,'PixelRegion',{[y y+h-1],[x x+w-1]},ind);

end

