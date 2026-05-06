function run_spatil_features(superDir, spatil_lib_dir, start_ind, end_ind)
% RUN_SPATIL_FEATURES Extract SpaTIL features for all patients
%
% Usage:
%   run_spatil_features(superDir, spatil_lib_dir, start_ind, end_ind)
%
% Arguments:
%   superDir      - Path to folder containing patient subfolders
%   spatil_lib_dir - Path to SpaTIL library directory (spatil_matlab folder)
%   start_ind     - Starting patient index (1-based)
%   end_ind       - Ending patient index

% Suppress console output, clear variables, and close figures
clc;
close all;

% Add SpaTIL paths
addpath(genpath(spatil_lib_dir));

% Convert inputs to doubles if they came in as strings
if ischar(start_ind) || isstring(start_ind)
    start_ind = str2double(start_ind);
end
if ischar(end_ind) || isstring(end_ind)
    end_ind = str2double(end_ind);
end

% Get list of all patients (folders)
patients = dir(superDir);
patients = patients([patients.isdir]); % Keep only directories
patients = patients(~ismember({patients.name}, {'.', '..'})); % Remove '.' and '..'

fprintf('Processing patients from index %d to %d.\n', start_ind, end_ind);

% Iterate over the specified subset of patients
for p = start_ind:min(end_ind, length(patients))
    patientDir = fullfile(superDir, patients(p).name);
    
    % Look for images in tumor/images
    imageDir = fullfile(patientDir, 'tumor', 'images');
    csvDir = fullfile(patientDir, 'csv_dump');
    
    % Ensure image and CSV directories exist
    if ~isfolder(imageDir) || ~isfolder(csvDir)
        fprintf('Skipping patient %s: Missing tumor/images or csv_dump directory.\n', patients(p).name);
        continue;
    end
    
    % Create the output directory for results
    resultsDir = fullfile(patientDir, 'spatil_results');
    imageFiles = dir(fullfile(imageDir, '*.png'));
    csvFiles = dir(fullfile(csvDir, '*_nuclei_classification.csv'));
    
    if isempty(csvFiles)
        fprintf('Skipping patient %s: No CSV files found (run SVM classifier first).\n', patients(p).name);
        continue;
    end
    
    % Check if resultsDir already exists and has results
    if isfolder(resultsDir)
        matFiles = dir(fullfile(resultsDir, '*.mat'));
        if numel(matFiles) >= numel(csvFiles)
            fprintf('Skipping patient %s: Results already exist (%d .mat files).\n', patients(p).name, numel(matFiles));
            continue;
        end
    end
    
    if ~isfolder(resultsDir)
        mkdir(resultsDir);
    end
    
    fprintf('\n========================================\n');
    fprintf('Processing patient: %s\n', patients(p).name);
    fprintf('Found %d images and %d CSV files\n', length(imageFiles), length(csvFiles));
    fprintf('========================================\n');
    
    patches_processed = 0;
    patches_skipped = 0;
    
    % Process each image and its corresponding CSV
    for i = 1:length(imageFiles)
        imgFile = imageFiles(i).name;
        imgPath = fullfile(imageDir, imgFile);
        
        % Construct CSV filename
        [~, imgName, ~] = fileparts(imgFile);
        csvFile = fullfile(csvDir, [imgName '_nuclei_classification.csv']);
        
        if ~isfile(csvFile)
            fprintf('  Skipping image %s: Corresponding CSV not found.\n', imgFile);
            patches_skipped = patches_skipped + 1;
            continue;
        end
        
        outputFile = fullfile(resultsDir, [imgName '_spatil_features.mat']);
        if isfile(outputFile)
            patches_skipped = patches_skipped + 1;
            continue;
        end
        
        try
            % Read image
            I = imread(imgPath);
            
            % Read CSV file
            nucleiData = readmatrix(csvFile);
            if size(nucleiData, 2) ~= 3
                fprintf('  Skipping image %s: CSV format incorrect.\n', imgFile);
                patches_skipped = patches_skipped + 1;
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
            [feat, featNames] = getSpaTILFeatures_v2(coords);
            
            % Save results
            save(outputFile, 'feat', 'featNames');
            
            patches_processed = patches_processed + 1;
            
        catch ME
            fprintf('  Error processing %s: %s\n', imgFile, ME.message);
            patches_skipped = patches_skipped + 1;
            continue;
        end
    end
    
    fprintf('Patient complete: %d processed, %d skipped\n', patches_processed, patches_skipped);
end

fprintf('\n========================================\n');
fprintf('SpaTIL feature extraction complete.\n');
fprintf('========================================\n');

end

