function E = getNucEntropy(I)
%GETNUCENTROPY Summary of this function goes here

J=I(:)';

%TODO: perform this center calculation automatically
ctrs=12.75:25.5:242.25;



H=hist(double(J),ctrs);
P=H/sum(H);

val=0;
for i=1:10
    if(P(i)~=0)
        val=val+P(i)*log2(P(i));
    end
end

E=val*-1;

end

