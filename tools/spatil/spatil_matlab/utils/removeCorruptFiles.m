function removeCorruptFiles(directory)

folderList=getFolderList([directory '/features/TIL_detection/']);
numFolders=length(folderList);

fprintf('<----- Looking for corrupt files ----->\n\n')

for i=1:numFolders
    files=dir([directory '/features/TIL_detection/' folderList(i).name '/*.mat']);
    numFiles=length(files);

    for j=1:numFiles

        try
            filePath=[directory '/features/TIL_detection/' folderList(i).name '/' files(j).name];
            data=load(filePath);
        catch err
            fprintf('Deleting corrupt file %s\n',files(j).name);
            delete(filePath);
        end

    end
end

fprintf('<----- File corruption search finished ----->\n\n')
end