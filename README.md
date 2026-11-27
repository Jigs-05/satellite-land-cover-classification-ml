# Satellite Land-Cover Classification Using Machine Learning

## Overview
This project implements a machine learning-based approach for classifying satellite images into different land-cover categories using the EuroSAT RGB dataset.

Five land-cover classes are considered:
- AnnualCrop
- Forest
- Industrial
- Residential
- River

## Methodology
1. Dataset preparation and image loading.
2. Extraction of RGB statistical features and GLCM texture features.
3. Feature standardization using training data.
4. Training and testing of three machine learning classifiers.
5. Performance evaluation using accuracy, precision, recall, F1-score and confusion matrices.

## Machine Learning Models
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)
- Random Forest (RF)

## Results

| Model | Accuracy |
|---|---:|
| SVM | 94.4% |
| KNN | 94.0% |
| Random Forest | 93.8% |

SVM achieved the highest overall classification accuracy on the test dataset.

Detailed evaluation results and visualizations are available in the [`results`](results/) directory.

## Technologies Used
- MATLAB
- Machine Learning
- Image Processing
- EuroSAT RGB Dataset

## Repository Contents
- `LandCover_Classification.m` – Main MATLAB implementation.
- `results/` – Confusion matrix, accuracy comparison and performance metrics.
- `docs/` – Project overview and methodology documentation.

## Dataset
The project uses a reduced subset of the EuroSAT RGB dataset containing 2,500 images across five land-cover classes (500 images per class).

The dataset is not included in this repository.

## Note
This is an academic machine learning project focused on satellite image classification using handcrafted image features and traditional machine learning algorithms.
