clc;
clear;
close all;

% Dataset path
datasetPath = '/MATLAB Drive/EuroSAT_Mini';

% Check dataset
if isfolder(datasetPath)
    disp('Dataset folder found!');
else
    error('Dataset folder not found. Check its location.');
end

% Read image dataset
imds = imageDatastore(datasetPath, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames');

% Display class distribution
countEachLabel(imds)

% Display one sample image from each class
classNames = categories(imds.Labels);

figure('Name', 'EuroSAT Sample Images');

for k = 1:numel(classNames)
    idx = find(imds.Labels == classNames{k}, 1);

    img = readimage(imds, idx);

    subplot(1, 5, k);
    imshow(img);
    title(classNames{k});
end

%% Feature Extraction - Pilot Dataset

% Select 500 images per class
rng(42);
imdsPilot = splitEachLabel(imds, 500, 'randomized');

numImages = numel(imdsPilot.Files);

features = zeros(numImages, 10);
labels = imdsPilot.Labels;

tic;

for i = 1:numImages

    img = readimage(imdsPilot, i);

    % Color features
    imgDouble = im2double(img);

    features(i,1:3) = squeeze(mean(mean(imgDouble,1),2))';
    features(i,4:6) = squeeze(std(reshape(imgDouble,[],3),0,1));

    % Texture features
    grayImg = rgb2gray(img);

    glcm = graycomatrix(grayImg, 'Offset', [0 1]);

    stats = graycoprops(glcm, ...
        {'Contrast','Correlation','Energy','Homogeneity'});

    corrValue = stats.Correlation;

    if ~isfinite(corrValue)
        corrValue = 0;
    end

    features(i,7:10) = [stats.Contrast, ...
        corrValue, stats.Energy, stats.Homogeneity];

    if mod(i,50) == 0
        fprintf('Processed %d / %d images\n', i, numImages);
    end

end

elapsedTime = toc;

fprintf('\nFeature extraction completed.\n');
fprintf('Feature matrix size: %d x %d\n', size(features));
fprintf('Execution time: %.2f seconds\n', elapsedTime);

%% Check for Invalid Feature Values

disp('NaN values in each feature column:');
disp(sum(isnan(features), 1));

disp('Infinite values in each feature column:');
disp(sum(isinf(features), 1));

disp('Feature names:');
disp({'Red Mean','Green Mean','Blue Mean', ...
    'Red Std','Green Std','Blue Std', ...
    'Contrast','Correlation','Energy','Homogeneity'});

%% Train-Test Split

rng(42);

cv = cvpartition(labels, 'HoldOut', 0.20);

XTrain = features(training(cv), :);
YTrain = labels(training(cv));

XTest = features(test(cv), :);
YTest = labels(test(cv));

fprintf('\nTraining samples: %d\n', size(XTrain,1));
fprintf('Testing samples: %d\n', size(XTest,1));

disp('Class distribution in training data:');
tabulate(YTrain);

disp('Class distribution in testing data:');
tabulate(YTest);
%% Feature Standardization

mu = mean(XTrain, 1);
sigma = std(XTrain, 0, 1);

sigma(sigma == 0) = 1;

XTrainZ = (XTrain - mu) ./ sigma;
XTestZ = (XTest - mu) ./ sigma;

disp('Feature standardization completed.');
%% SVM Classifier

svmTemplate = templateSVM( ...
    'KernelFunction', 'linear');

svmModel = fitcecoc(XTrainZ, YTrain, ...
    'Learners', svmTemplate);

YPredSVM = predict(svmModel, XTestZ);

disp('SVM training completed.');
%% KNN Classifier

knnModel = fitcknn(XTrainZ, YTrain, ...
    'NumNeighbors', 5);

YPredKNN = predict(knnModel, XTestZ);

disp('KNN training completed.');

%% Random Forest Classifier

rfModel = TreeBagger(50, XTrain, YTrain, ...
    'Method', 'classification');

YPredRF = categorical(predict(rfModel, XTest));

disp('Random Forest training completed.');

%% Model Evaluation

% SVM Accuracy
accuracySVM = sum(YPredSVM == YTest) / numel(YTest) * 100;

% KNN Accuracy
accuracyKNN = sum(YPredKNN == YTest) / numel(YTest) * 100;

% Random Forest Accuracy
accuracyRF = sum(YPredRF == YTest) / numel(YTest) * 100;

% Comparison Table
Model = {'SVM'; 'KNN'; 'Random Forest'};
Accuracy = [accuracySVM; accuracyKNN; accuracyRF];

Results = table(Model, Accuracy);

disp('MODEL PERFORMANCE COMPARISON');
disp(Results);
%% Confusion Matrix - SVM

figure;
confusionchart(YTest, YPredSVM);

title('SVM - Confusion Matrix');

%% Performance Metrics

classNames = categories(YTest);

% SVM
C_SVM = confusionmat(YTest, YPredSVM);
precisionSVM = diag(C_SVM)' ./ sum(C_SVM,1) * 100;
recallSVM = diag(C_SVM)' ./ sum(C_SVM,2)' * 100;
f1SVM = 2 * (precisionSVM .* recallSVM) ./ ...
    (precisionSVM + recallSVM);

% KNN
C_KNN = confusionmat(YTest, YPredKNN);
precisionKNN = diag(C_KNN)' ./ sum(C_KNN,1) * 100;
recallKNN = diag(C_KNN)' ./ sum(C_KNN,2)' * 100;
f1KNN = 2 * (precisionKNN .* recallKNN) ./ ...
    (precisionKNN + recallKNN);

% Random Forest
C_RF = confusionmat(YTest, YPredRF);
precisionRF = diag(C_RF)' ./ sum(C_RF,1) * 100;
recallRF = diag(C_RF)' ./ sum(C_RF,2)' * 100;
f1RF = 2 * (precisionRF .* recallRF) ./ ...
    (precisionRF + recallRF);

disp('Performance metrics calculated.');
%% Save Performance Metrics

SVM_Results = table(classNames, precisionSVM', recallSVM', f1SVM');
KNN_Results = table(classNames, precisionKNN', recallKNN', f1KNN');
RF_Results = table(classNames, precisionRF', recallRF', f1RF');

save('Performance_Metrics.mat', ...
    'SVM_Results', 'KNN_Results', 'RF_Results');

disp('Performance metrics saved.');

%% Single Image Prediction Demo

disp('Select a satellite image for prediction.');

[file, path] = uigetfile( ...
    {'*.jpg;*.jpeg;*.png;*.tif;*.tiff', ...
    'Satellite Images (*.jpg, *.png, *.tif)'}, ...
    'Select a Satellite Image');

if isequal(file, 0)
    disp('No image selected.');
else

    % Read selected image
    testImg = imread(fullfile(path, file));

    % Ensure RGB format
    if size(testImg, 3) == 1
        testImg = repmat(testImg, [1 1 3]);
    elseif size(testImg, 3) == 4
        testImg = testImg(:,:,1:3);
    end

    % Extract the same 10 features
    imgDouble = im2double(testImg);

    testFeatures = zeros(1, 10);

    % Color features
    testFeatures(1:3) = squeeze(mean(mean(imgDouble,1),2))';
    testFeatures(4:6) = squeeze(std(reshape(imgDouble,[],3),0,1));

    % Texture features
    grayImg = rgb2gray(testImg);

    glcm = graycomatrix(grayImg, 'Offset', [0 1]);

    stats = graycoprops(glcm, ...
        {'Contrast','Correlation','Energy','Homogeneity'});

    corrValue = stats.Correlation;

    if ~isfinite(corrValue)
        corrValue = 0;
    end

    testFeatures(7:10) = [stats.Contrast, ...
        corrValue, stats.Energy, stats.Homogeneity];

    % Standardize features for SVM and KNN
    testFeaturesZ = (testFeatures - mu) ./ sigma;

    % Predict using all three classifiers
    predSVM = predict(svmModel, testFeaturesZ);
    predKNN = predict(knnModel, testFeaturesZ);
    predRF = categorical(predict(rfModel, testFeatures));

    % Display predictions
    figure('Name', 'Satellite Image Prediction');

    imshow(testImg);
    title('Selected Satellite Image');

    disp('SINGLE IMAGE PREDICTION RESULTS');

    Prediction = [string(predSVM); ...
        string(predKNN); ...
        string(predRF)];

    Model = ["SVM"; "KNN"; "Random Forest"];

    PredictionResults = table(Model, Prediction);

    disp(PredictionResults);

end
