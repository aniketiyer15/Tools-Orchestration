function val  = alphasToText(alphas)
%ALPHASTOTEXT Summary of this function goes here
%   Detailed explanation goes here
val={};
for i=1:length(alphas)
    val=[val;erase(sprintf('%.2f',alphas(i)),'0.')];
end

end