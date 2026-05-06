function processPatientData(superDir, start_ind, end_ind)
% processPatientData: Processes image and CSV data for a range of patients.
%
% Syntax:
%   processPatientData(superDir, start_ind, end_ind)
%
% Inputs:
%   superDir  - Path to the directory containing patient folders.
%   start_ind - The starting index of the patient folder to process.
%   end_ind   - The ending index of the patient folder to process.

% Suppress console output, clear variables, and close figures
clc;
close all;


% if they came in as strings, turn them into doubles
if ischar(start_ind) || isstring(start_ind)
    start_ind = str2double(start_ind);
end
if ischar(end_ind)   || isstring(end_ind)
    end_ind   = str2double(end_ind);
end

% % Setup paths
% scriptDir = '/scratch/hmaurya/spatil_matlab';
% % Add all subdirectories to the MATLAB path
% folders = genpath(scriptDir);
% addpath(folders);

% Get list of all patients (folders)
patients = dir(superDir);
patients = patients([patients.isdir]); % Keep only directories
patients = patients(~ismember({patients.name}, {'.', '..'})); % Remove '.' and '..'

% --- Input Validation ---
% num_patients = length(patients);
% if start_ind < 1 || end_ind > num_patients || start_ind > end_ind
%     error('Invalid index range. Ensure start_ind >= 1, end_ind <= %d, and start_ind <= end_ind.', num_patients);
% end

fprintf('Processing patients from index %d to %d.\n', start_ind, end_ind);

% --- Iterate over the specified subset of patients ---
for p = start_ind:end_ind
    patientDir = fullfile(superDir, patients(p).name);
    imageDir = fullfile(patientDir, 'images');
    csvDir = fullfile(patientDir, 'csv_dump');

    % Ensure image and CSV directories exist
    if ~isfolder(imageDir) || ~isfolder(csvDir)
        fprintf('Skipping patient %s: Missing image or CSV directory.\n', patients(p).name);
        continue;
    end

    % Create the output directory for results
    resultsDir = fullfile(patientDir, 'spatil_results');
    imageFiles = dir(fullfile(imageDir, 'patch_0_*.png'));
    csvFiles = dir(fullfile(csvDir, '*_nuclei_classification.csv'));

    % check if resultsDir already exists then skip processing
    if isfolder(resultsDir)
        matFiles = dir(fullfile(resultsDir, '*.mat'));

        if numel(matFiles) == numel(csvFiles)
            fprintf('Skipping patient %s: Results directory already exists and contains more than one .mat file.\n', patients(p).name);
            continue;
        end
    end
    if ~isfolder(resultsDir)
        mkdir(resultsDir);
    end

    % Get list of all images in the folder

    % Process each image and its corresponding CSV
    for i = 1:length(imageFiles)
        imgFile = imageFiles(i).name;
        imgPath = fullfile(imageDir, imgFile);

        % Construct CSV filename
        [~, imgName, ~] = fileparts(imgFile);
        csvFile = fullfile(csvDir, [imgName '_nuclei_classification.csv']);

        if ~isfile(csvFile)
            fprintf('Skipping image %s: Corresponding CSV not found.\n', imgFile);
            continue;
        end
        outputFile = fullfile(resultsDir, [imgName '_spatil_features.mat']);
        if isfile(outputFile)
            fprintf('Skipping image %s: Output file already exists.\n', imgFile);
            continue;
        end

        % Read image
        I = imread(imgPath);

        % Read CSV file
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
        save(outputFile, 'feat', 'featNames');

        fprintf('Processed and saved features for: %s\n', imgFile);
    end
end

fprintf('Processing complete.');

end