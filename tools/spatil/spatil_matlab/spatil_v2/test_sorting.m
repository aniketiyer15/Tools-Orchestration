clear;clc;

AA=[100 150 170 200;180 200 210 220;170 190 195 200];
BB=AA(:);
[~,idx]=sort(BB);
[i, j] = ind2sub(size(AA), idx);