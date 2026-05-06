function removeProblematicTiles(resultFolder)

cases=getFolderList([resultFolder '/features/TIL_detection/']);
numCases=length(cases);

fprintf('<----- Looking for problematic tiles ----->\n');

for j=1:numCases


    fprintf('Checking img %d/%d: %s\n',j,numCases,cases(j).name);

    excFolder=[resultFolder '/features/TIL_detection/' cases(j).name '/excluded/'];
    mkdir(excFolder);

    files=dir([resultFolder '/features/TIL_detection/' cases(j).name '/*.mat']);
    numFiles=length(files);

    for k=1:numFiles
        dataFile=[resultFolder '/features/TIL_detection/' cases(j).name '/' files(k).name];

        try
            data=load(dataFile);
            if size(data.DentilFeat,2)~=19
                fprintf(' > Excluding file %s\n',files(k).name);
                delete([resultFolder '/features/CompiledTILFeat/' cases(j).name '.mat']);
                %delete(dataFile);
                movefile(dataFile, [excFolder files(k).name]);
            end
        catch err
            fprintf(' !!!!! Removing corrupt file %s\n',files(k).name);
            delete(dataFile);
        end
    end
 
end

fprintf('<----- Problematic tile search finished ----->\n\n')

end