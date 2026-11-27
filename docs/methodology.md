# Project Methodology

## 1. Dataset Preparation
A subset of the EuroSAT RGB dataset containing 2,500 images was used. The images belong to five land-cover classes: AnnualCrop, Forest, Industrial, Residential and River, with 500 images per class.

The dataset was divided into 80% training data and 20% testing data.

## 2. Image Processing and Feature Extraction
Each RGB image was processed to extract ten features:

- **Colour features:** Mean and standard deviation of the red, green and blue channels.
- **Texture features:** Contrast, correlation, energy and homogeneity calculated using the Gray-Level Co-occurrence Matrix (GLCM).

These features were combined into a numerical feature matrix for classification.

## 3. Model Development
Three machine learning classifiers were implemented:

- **Support Vector Machine (SVM):** Linear kernel with ECOC for multiclass classification.
- **K-Nearest Neighbors (KNN):** Five nearest neighbors.
- **Random Forest:** An ensemble of 50 decision trees.

## 4. Feature Standardization
The extracted features were standardized using the mean and standard deviation calculated from the training data. The same values were then applied to the test data. This was done for SVM and KNN; Random Forest was trained using the original features.

## 5. Model Evaluation
The trained classifiers were evaluated on the held-out test dataset using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

## 6. Model Comparison
The performance of all three classifiers was compared using their test accuracy and class-wise evaluation metrics.

SVM achieved the highest overall accuracy of 94.4%, followed by KNN at 94.0% and Random Forest at 93.8%.

## 7. Single-Image Prediction

A prediction module was added to test individual satellite images outside the training workflow. The selected image undergoes the same 10-feature extraction process used during model training.

The extracted features are standardized using the training dataset parameters for SVM and KNN. Random Forest uses the original feature values.

All three trained classifiers generate a land-cover prediction for the selected image.
