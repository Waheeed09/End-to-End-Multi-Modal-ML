# Multimodal Machine Learning Suite

An end-to-end Machine Learning project developed for the **Faculty of Computers & Artificial Intelligence — Capital University**. This repository demonstrates a complete, rigorous ML workflow across three distinct data modalities: **Numerical (Regression)**, **Image (Classification & Clustering)**, and **Text (NLP Classification)**, integrated into a unified interactive Graphical User Interface (GUI).

---

## 🎯 Project Objectives

The core focus of this project is applying sound machine learning methodology, proper data engineering, and justified analytical comparisons:
* **End-to-End Data Engineering:** Exploring and preprocessing raw datasets (handling missing values, encoding, scaling, image resizing/feature extraction, and text cleaning).
* **Strict Data Hygiene:** Preventing data leakage by fitting all transformers (scalers, vectorizers, PCA) exclusively on training data, and using validation sets/cross-validation for hyperparameter tuning before a single final evaluation on unseen test data.
* **Model Comparison & Justification:** Training multiple algorithms per modality, evaluating them with domain-appropriate metrics, and analyzing error patterns and performance trade-offs.
* **Deployment Readiness:** Saving trained models and serving real-time predictions through an interactive GUI without retraining.

---

## 🧩 Project Architecture & Modalities

### Part A: Numerical Data — Regression
* **Objective:** Predict a continuous numerical target variable from structured tabular data.
* **Workflow:**
  * **Exploratory Data Analysis (EDA):** Summary statistics, feature distributions (histograms), and correlation analysis.
  * **Preprocessing:** Missing value imputation, categorical feature encoding, and numerical feature scaling.
  * **Models:** `Linear Regression` and `KNN Regressor` (with hyperparameter tuning on the validation set, e.g., optimal $k$).
  * **Evaluation:** Evaluated on the test set using **MAE**, **RMSE**, and **$R^2$**, accompanied by **Predicted vs. Actual** scatter plots.

### Part B: Image Data — Supervised Classification & Unsupervised Clustering
* **Objective:** Classify images across 3 to 5 balanced categories and compare supervised learning against unsupervised clustering.
* **Workflow:**
  * **Preprocessing & Feature Extraction:** Resizing all images to fixed dimensions, pixel normalization, and extracting numerical representations (flattened raw pixels, HOG, color histograms, or PCA).
  * **Supervised Models:** `Logistic Regression` and `KNN Classifier` tuned via the validation set.
  * **Unsupervised Clustering:** `K-Means` clustering evaluated via **Silhouette Score** and mapped to ground-truth labels (majority voting per cluster) to compare unsupervised grouping against supervised classification.
  * **Evaluation:** **Accuracy**, **Confusion Matrix**, and per-class **Precision, Recall, and F1-Score**.

### Part C: Text Data — NLP Classification
* **Objective:** Categorize raw text documents into distinct classes.
* **Workflow:**
  * **Text Preprocessing:** Lowercasing, stripping HTML tags, and removing punctuation, numbers, and stopwords.
  * **Feature Extraction:** Vectorizing text using **Bag of Words (BoW)** or **TF-IDF** with a defined vocabulary size.
  * **Models:** `Logistic Regression` and `Linear SVM` tuned via the validation set.
  * **Evaluation:** **Accuracy**, **Confusion Matrix**, and per-class **Precision, Recall, and F1-Score**.

### Part D: Interactive GUI
* **Objective:** Provide a unified, user-friendly interface (built with Streamlit / Gradio / Tkinter) that loads pre-trained serialized models to perform live inference across all three modalities:
  1. **Numerical Tab:** Input feature values to predict continuous outcomes.
  2. **Image Tab:** Upload an image to get predicted class labels.
  3. **Text Tab:** Enter raw text to receive real-time category predictions.

---

## ⚙️ Technical Standards & Methodology

* **Data Splitting:** Every dataset is partitioned into **Training (70%)**, **Validation (15%)**, and **Test (15%)** sets (using stratified splitting for classification tasks to preserve class distributions).
* **Zero Data Leakage:** All preprocessing pipelines (`StandardScaler`, `MinMaxScaler`, `TfidfVectorizer`, `PCA`, etc.) are fitted strictly on the training split.
* **Reproducibility:** Fixed `random_state` across all data splits, initializations, and model training steps to ensure deterministic, reproducible results.
* **Raw Data Integrity:** All preprocessing and feature engineering pipelines are built directly on raw, uncleaned source datasets.

---

## 🌟 Bonus Extensions *(Optional / Implemented)*
* **Ensemble Learning:** Combining base models using Voting, Bagging, Boosting, or Stacking and benchmarking against individual models.
* **From-Scratch Implementation:** Implementing a core algorithm (e.g., Linear or Logistic Regression via Gradient Descent) using pure `NumPy` and comparing performance with `scikit-learn`.
* **Arabic NLP Support:** Extending Part C to handle Arabic text classification with specialized morphological/language preprocessing.

---

## 📁 Repository Structure

```text
├── part_a_numerical/    # EDA, preprocessing, training, and evaluation for regression
├── part_b_images/       # Image preprocessing, feature extraction, classification & K-Means
├── part_c_text/         # NLP text cleaning, vectorization, and classification notebooks
├── gui/                 # Interactive application loading saved models for inference
├── models/              # Serialized pre-trained models and preprocessing artifacts
├── requirements.txt     # Project dependencies
└── README.md            # Project documentation
