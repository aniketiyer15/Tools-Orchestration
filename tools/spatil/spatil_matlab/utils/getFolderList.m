function folders=getFolderList(inputFolder)

% folders=dir(inputFolder);
% numFolders=length(folders);
% for k = numFolders:-1:1
%     % remove non-folders
%     if ~folders(k).isdir
%         folders(k) = [];
%         continue
%     end
%     % remove folders starting with .
%     fname = folders(k).name;
%     if fname(1) == '.'
%         folders(k) = [];
%     end
% end

folders=dir(inputFolder);
folders(~([folders.isdir] & ~strcmp({folders.name},'.') & ~strcmp({folders.name},'..')))=[];

end

