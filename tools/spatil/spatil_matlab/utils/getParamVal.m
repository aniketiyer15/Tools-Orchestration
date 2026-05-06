function val = getParamVal(args,name,default)
%GETPARAMVAL Assigns to 'val' the value of the parameter 'name'. If it is 
% not defined in 'args', the 'default' value is assigned.

if ~isfield(args,name)
    val=default;
else
    val=args.(name);
end

end