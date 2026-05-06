% addpath("/data/hmaurya/matlab_svm_classifier/models")
% addpath("/data/hmaurya/matlab_svm_classifier/staining_normalization")


% super_patient_dir_path = "/home/hmaurya/emory_ts/personal_space/HMAURYA/tanmoy_vis_paper/spaTIL/wsigeneral/train/2048x2048_2048x2048";
% lympModel=load('models/lymp_svm_matlab_wsi.mat'); % trained models

% % super_patient_dir_path has patients, each patient has images in images and masks in super_patient_dir_path/patient/hovernet_results/png

% % Iterate over all patients
% patients = dir(super_patient_dir_path);

% for i = 1:length(patients)
%   patient = patients(i);
%   disp(patient);
%   if ~patient.isdir || strcmp(patient.name, '.') || strcmp(patient.name, '..')
%     continue;
%   end
  
%   images_super_dir_path = fullfile(super_patient_dir_path, patient.name, 'images');
%   masks_super_dir_path = fullfile(super_patient_dir_path, patient.name, 'cell_masks');
  
%   % Iterate over all images and masks in the specified directories
%   image_files = dir(fullfile(images_super_dir_path, '*.png'));
%   mask_files = dir(fullfile(masks_super_dir_path, '*.png'));
  
%   for k = 1:length(image_files)
%     image_path = fullfile(images_super_dir_path, image_files(k).name);
%     mask_path = fullfile(masks_super_dir_path, mask_files(k).name);
%     [~, name, ~] = fileparts(image_files(k).name);
%     csv_dump_dir = fullfile(super_patient_dir_path, patient.name, 'csv_dump');
%     csv_filename = fullfile(csv_dump_dir, [name, '_nuclei_classification.csv']);

%     if exist(csv_filename, 'file')
%       continue;
%     end
    
%     I = imread(image_path); % original image
%     M = imread(mask_path); % mask (nuclei segmentation)
    
%     % Run the lymphocyte classification model
%     [centroids, isLymphocyte] = runLympClassificationModel(I, M, lympModel.model);
    
%     % Save the centroids and the class of each centroid in a csv file
%     % Create the csv_dump directory if it doesn't exist
%     % if ~exist(csv_dump_dir, 'dir')
%     %   mkdir(csv_dump_dir);
%     % end
    
%     % Save the centroids and the class of each centroid in a csv file
%     csvwrite(csv_filename, [centroids, isLymphocyte]);
%   end
% end

% Add necessary paths
addpath("/data/hmaurya/matlab_svm_classifier/models")
addpath("/data/hmaurya/matlab_svm_classifier/staining_normalization")

% Base directory containing all patients
super_patient_dir_path = "/home/hmaurya/emory_ts/personal_space/HMAURYA/tanmoy_vis_paper/spaTIL/wsigeneral/train/2048x2048_2048x2048";

% Load trained lymphocyte SVM model
lympModel = load('models/lymp_svm_matlab_wsi.mat');

% Get list of patient folders
patients = dir(super_patient_dir_path);

for i = 2:numel(patients)
    patient = patients(i);
    % Skip non-folders and '.' / '..'
    if ~patient.isdir || startsWith(patient.name, '.')
        continue;
    end

    % Paths to this patient's images and masks
    images_super_dir_path = fullfile(super_patient_dir_path, patient.name, 'images');
    masks_super_dir_path  = fullfile(super_patient_dir_path, patient.name, 'cell_masks');

    % List all PNG images in the images folder
    image_files = dir(fullfile(images_super_dir_path, '*.png'));

    for k = 1:numel(image_files)
        % Full path to the current image
        image_path = fullfile(images_super_dir_path, image_files(k).name);

        % Derive mask filename from image base name
        [~, baseName, ~] = fileparts(image_files(k).name);
        mask_name = [baseName, '.png'];
        mask_path = fullfile(masks_super_dir_path, mask_name);

        % If corresponding mask is missing, skip with a warning
        if ~exist(mask_path, 'file')
            warning('No mask found for %s (patient: %s) — skipping.', image_files(k).name, patient.name);
            continue;
        end

        % Ensure csv_dump directory exists
        csv_dump_dir = fullfile(super_patient_dir_path, patient.name, 'csv_dump');
        if ~exist(csv_dump_dir, 'dir')
            mkdir(csv_dump_dir);
        end

        % CSV output filename
        csv_filename = fullfile(csv_dump_dir, [baseName, '_nuclei_classification.csv']);
        if exist(csv_filename, 'file')
            % Already processed
            continue;
        end

        % Read image and mask
        I = imread(image_path);
        M = imread(mask_path);

        % Run lymphocyte classification
        [centroids, isLymphocyte] = runLympClassificationModel(I, M, lympModel.model);

        % Write results to CSV (columns: x, y, isLymphocyte)
        writematrix([centroids, isLymphocyte], csv_filename);
    end
end

