clc; clear; close all;
%addpath('/data/user/matlab_script');
%addpath("/data/user/matlab_script/spatil_v1/libs_depen");
%addpath("/data/user/matlab_script/libs/arch_features")
scriptDir = '/data/user/matlab_script';

% Add all subdirectories to the MATLAB path
folders = genpath(scriptDir);
addpath(folders);
% Define the super directory
superDir = '/home/user/emory_ts/personal_space/USER/global_spatil';
output_dump_dir = "/home/user/e_ts/personal_space/USER/global_spatil/global_spatil_features";
% Get list of all patients (folders)
patients = dir(superDir);
patients = patients(~ismember({patients.name}, {'.', '..'})); % Remove '.' and '..'

% Iterate over each patient
for p = 1:length(patients)
  
    csvFile = fullfile(superDir, patients(p).name);
    if ~isfile(csvFile)
        fprintf('Skipping patient %s: Corresponding CSV not found.\n', patients(p).name);
        continue;
    end


    nucleiData = readmatrix(csvFile);
    if size(nucleiData, 2) ~= 3
        fprintf('Skipping image %s: CSV format incorrect.\n', imgFile);
        continue;
    end
    
    % Extract x, y coordinates and class labels
    x = nucleiData(:,1);
    y = nucleiData(:,2);
    isLymphocyte = nucleiData(:,3) == 1;
    
    % Store coordinates into cell array
    nucleiCentroids = [x, y];
    coords = {nucleiCentroids(isLymphocyte,:), nucleiCentroids(~isLymphocyte,:)};

    % Compute spatial features
    hold on;
    [feat, featNames] = getSpaTILFeatures_v2(coords);
    hold off;

    % Save results
    outputFile = fullfile(output_dump_dir, [patients(p).name '_spatil_features.mat']);
    save(outputFile, 'feat', 'featNames');
    
    fprintf('Processed and saved features for: %s\n', imgFile);
end

disp('Processing complete.');
