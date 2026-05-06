function classifyLymphocytes(superPatientDir, modelFile, startIdx, endIdx)
%CLASSIFYLYMPHOCYTES  Run lymphocyte SVM on a directory of patients/images.
%
%   classifyLymphocytes(superPatientDir, modelFile, startIdx)
%     superPatientDir : path to your “super_patient_dir_path”
%     modelFile       : full path to the .mat file with your trained model
%     startIdx        : (optional) index of the first patient to process
%
% Example:
%   classifyLymphocytes( ...
%     "/group/.../train/2048x2048_2048x2048", ...
%     "/scratch/.../lymp_svm_matlab_wsi.mat", ...
%     900);

    arguments
        superPatientDir    (1,:) char
        modelFile          (1,:) char
        startIdx           = "1" % default to 1
        endIdx             = "end" % default to last patient
    end
    % Convert it to a numeric scalar
    if isstring(startIdx) || ischar(startIdx)
        startIdx = str2double(startIdx);
    else
        startIdx = startIdx;
    end
    if isstring(endIdx) || ischar(endIdx)
        endIdx = str2double(endIdx);
    else
        endIdx = endIdx;
    end
    % load your model
    fprintf('Loading model from %s...\n', modelFile);
    data = load(modelFile);           %# loads into struct `data`
    lympModel = data.model;           %# assumes your .mat file has variable `model`

    % list patients
    patients = dir(superPatientDir);

    % iterate, starting at startIdx
    for i = startIdx : endIdx
        patient = patients(i);
        fprintf('Processing patient: %s\n', patient.name);
        if ~patient.isdir || startsWith(patient.name, '.')
            continue;
        end

        imagesDir = fullfile(superPatientDir, patient.name, 'images');
        masksDir  = fullfile(superPatientDir, patient.name, 'masks');
        imageFiles = dir(fullfile(imagesDir, '*.png'));
        maskFiles  = dir(fullfile(masksDir,  '*.png'));

        for k = 1 : numel(imageFiles)
            imgName = imageFiles(k).name;
            fprintf('  Image: %s\n', imgName);
            csvDir = fullfile(superPatientDir, patient.name, 'csv_dump');
            if isfolder(csvDir)
                csvFiles = dir(fullfile(csvDir, '*.csv'));
                imgFiles = dir(fullfile(imagesDir, '*.png'));
                if numel(csvFiles) == numel(imgFiles)
                    fprintf('    Number of CSV files matches number of images, skipping patient...\n');
                    break;
                end
            end
            imgPath  = fullfile(imagesDir, imgName);
            maskPath = fullfile(masksDir, imgName);
            if ~isfile(imgPath) || ~isfile(maskPath)
                fprintf('    Missing image or mask, skipping...\n');
                continue;
            end
            [~, base, ~] = fileparts(imgName);
            csvFile = fullfile(csvDir, base + "_nuclei_classification.csv");
            if isfile(csvFile)
                fprintf('    Already processed, skipping...\n');
                continue;
            end

            I = imread(imgPath);
            M = imread(maskPath);
            if all(M(:)==0)
                fprintf('    Empty mask, skipping...\n');
                continue;
            end
            try
                [centroids, isLymphocyte] = ...
                    runLympClassificationModel(I, M, lympModel);
            catch ME
                fprintf('    Error on %s: %s\n', imgName, ME.message);
                continue;
            end

            % prepare output CSV
            if ~isfolder(csvDir)
                mkdir(csvDir)
            end
            if ~isfile(csvFile)
                writematrix([centroids, isLymphocyte], csvFile);
                fprintf('    Wrote %s\n', csvFile);
            end
        end
    end
end
