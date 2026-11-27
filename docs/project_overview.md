# Project Overview

## Project Title
Satellite Land-Cover Classification Using Machine Learning

## Objective
To classify satellite images into different land-cover categories using image processing and traditional machine learning techniques.

## Dataset
A subset of the EuroSAT RGB dataset containing 2,500 images across five classes, with 500 images per class:
- AnnualCrop
- Forest
- Industrial
- Residential
- River

## Methodology
- Extracted 10 image features, including RGB statistical features and GLCM texture features.
- Used an 80:20 training-testing split.
- Implemented three classifiers: Linear SVM, KNN (k = 5) and Random Forest (50 trees).
- Evaluated performance using accuracy, precision, recall, F1-score and confusion matrices.
- Added a single-image prediction module to classify external satellite images using all three trained models.

## Results

| Model | Test Accuracy |
|---|---:|
| SVM | 94.4% |
| KNN | 94.0% |
| Random Forest | 93.8% |

## Tools
MATLAB, Image Processing Toolbox, Statistics and Machine Learning Toolbox.
