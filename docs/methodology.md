# Project Methodology

## 1. Dataset
The project will use the EuroSAT RGB satellite image dataset. Images will be organized according to their land-cover categories.

## 2. Image Preprocessing
- Load RGB satellite images.
- Resize images to a consistent dimension if required.
- Convert images into numerical feature representations.
- Prepare the extracted features and corresponding labels.

## 3. Feature Extraction
Extract useful image features, initially focusing on:
- Colour features.
- Texture features.
- Statistical image features.

## 4. Model Development
Train and compare the following machine learning algorithms:
- Support Vector Machine (SVM).
- K-Nearest Neighbors (KNN).
- Random Forest.

## 5. Model Evaluation
Evaluate the trained models using:
- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.

## 6. Unseen Image Testing
Use the selected trained model to predict the land-cover category of images that were not used during training.

## 7. Model Comparison
Compare the performance of the selected algorithms and identify the most suitable model for the classification task.
