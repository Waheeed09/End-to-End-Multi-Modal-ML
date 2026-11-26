# Multi-Modal Machine Learning Pipeline & Interactive GUI

An end-to-end Machine Learning project developed for the **Machine Learning Course** at the **Faculty of Computers & Artificial Intelligence, Capital University**.

This project tackles three distinct real-world Machine Learning problems—**Numerical Regression**, **Image Classification & Clustering**, and **Text Classification**—guiding raw, uncleaned data through exploration, preprocessing, feature engineering, hyperparameter tuning, rigorous evaluation, and deployment inside an interactive Graphical User Interface (GUI).

---

## 🎯 Project Vision & Core Objectives

Rather than treating machine learning as isolated model training, this project is designed as a complete, disciplined engineering workflow across three fundamentally different data modalities (tabular numbers, visual pixels, and unstructured text). 

The primary objectives of the project are:
1. **End-to-End Data Preparation:** Working directly with raw, uncleaned datasets to perform thorough Exploratory Data Analysis (EDA), handle missing values, encode categorical variables, normalize image pixels, and sanitize noisy text.
2. **Feature Engineering & Representation:** Converting unstructured modalities (images and natural language) into structured numerical feature vectors that classical ML algorithms can effectively learn from.
3. **Methodological Rigor & Data Splitting:** Partitioning datasets systematically into Training, Validation, and Test splits (e.g., $70\% / 15\% / 15\%$), utilizing stratified sampling for classification tasks to preserve exact class proportions.
4. **Leakage-Free Modeling & Tuning:** Preventing data leakage by fitting all scalers, encoders, vectorizers, and dimensionality reduction transformers exclusively on the training set, while conducting all hyperparameter tuning solely on the validation set (or via cross-validation).
5. **Empirical Comparison & Error Analysis:** Evaluating models on an untouched test set using task-appropriate metrics, analyzing confusion patterns, and providing clear, evidence-backed justifications for why certain models outperform others.
6. **Model Persistence & Deployment:** Serializing trained models and preprocessing pipelines so they can be loaded into a standalone GUI for real-time inference on unseen user inputs without retraining.

---

## 🗂️ Repository Architecture

The codebase is organized into modular components separating each data modality, model artifacts, and the user interface:

```text
├── part_a_numerical/      # Tabular EDA, preprocessing, and Regression models (Linear Regression & KNN)
├── part_b_images/         # Image resizing, feature extraction, Supervised Classification & K-Means Clustering
├── part_c_text/           # NLP text cleaning, vectorization, and Text Classification (LogReg & Linear SVM)
├── gui/                   # Interactive GUI application for live multi-modal predictions
├── models/                # Saved trained models, scalers, encoders, and vectorizers
├── requirements.txt       # Project dependencies
└── README.md              # Project overview and documentation
```

---

## 🔬 Detailed Breakdown of Project Modules

### Part A: Numerical Data — Regression Analysis
* **Task & Scope:** Predicting a continuous numerical target variable (such as pricing, cost, or demand) from a real-world tabular dataset containing at least $1,000$ records.
* **Exploratory Data Analysis (EDA):** Investigating feature distributions via summary statistics and histograms, identifying skewness or outliers, and analyzing linear/non-linear relationships through correlation matrices.
* **Preprocessing Pipeline:** Imputing missing values, encoding categorical features into numerical representations, and applying feature scaling (critical for distance-based algorithms like KNN).
* **Modeling & Validation:** Training and comparing a parametric baseline (**Linear Regression**) against a non-parametric, instance-based learner (**K-Nearest Neighbors Regressor**), tuning hyperparameters such as the number of neighbors ($k$) on the validation set.
* **Evaluation & Diagnostics:** Assessing test set generalization using Mean Absolute Error ($\text{MAE}$), Root Mean Squared Error ($\text{RMSE}$), and the Coefficient of Determination ($R^2$), complemented by **Predicted vs. Actual** scatter plots to visually inspect residual errors.

### Part B: Image Data — Supervised Classification vs. Unsupervised Clustering
* **Task & Scope:** Classifying visual data across $3\text{--}5$ balanced categories ($\ge 100$ images per class) while contrasting supervised learning against unsupervised pattern discovery.
* **Image Preprocessing & Feature Extraction:** Standardizing all images to fixed spatial dimensions, normalizing pixel intensities, and extracting discriminative features—ranging from flattened raw pixel arrays to domain-specific representations like **Histogram of Oriented Gradients (HOG)**, **Color Histograms**, or **Principal Component Analysis (PCA)**.
* **Supervised Classification:** Training and tuning **Logistic Regression** and **K-Nearest Neighbors (KNN) Classifier** on the extracted visual features using the validation set.
* **Unsupervised Clustering (K-Means):** Applying **K-Means** without ground-truth labels to discover natural groupings in the feature space. Each resulting cluster is mapped to its majority true class label to evaluate post-hoc classification accuracy, alongside computing the **Silhouette Score** to measure cluster cohesion and separation. This highlights the fundamental differences between discriminative boundary learning and unsupervised centroid grouping.
* **Evaluation & Diagnostics:** Reporting overall Accuracy, Confusion Matrices to pinpoint visually confused classes, and per-class Precision, Recall, and F1-Scores.

### Part C: Text Data — Natural Language Classification
* **Task & Scope:** Categorizing raw text documents (such as spam detection, sentiment analysis, or topic categorization) across a dataset of at least $1,000$ labeled samples.
* **NLP Preprocessing Pipeline:** Cleaning noisy raw text by lowercasing, stripping HTML tags, removing punctuation, numbers, and stopwords, and normalizing tokens to reduce vocabulary noise.
* **Text Vectorization:** Converting cleaned text corpora into sparse numerical matrices using **Bag of Words (BoW)** or **TF-IDF (Term Frequency-Inverse Document Frequency)** with a defined, controlled vocabulary size.
* **Modeling & Validation:** Training and tuning two strong linear classifiers suited for high-dimensional sparse text spaces: **Logistic Regression** and **Linear Support Vector Machine (Linear SVM)**.
* **Evaluation & Diagnostics:** Measuring test set performance via overall Accuracy, Confusion Matrices, and per-class Precision, Recall, and F1-Scores to evaluate how well each classifier handles class boundaries and ambiguous phrasing.

### Part D: Interactive Multi-Modal GUI
* **Purpose:** Bridging the gap between offline notebook experiments and end-user usability by wrapping all three pipelines into a single interactive application (built with Streamlit, Gradio, or Tkinter).
* **Workflow:** The interface provides dedicated tabs for **Numerical**, **Image**, and **Text** inputs. Under the hood, it loads the pre-trained models and fitted preprocessing transformers directly from the `models/` directory, applying the exact transformations used during training to generate instant predictions without retraining.

---

## 🌟 Extended & Bonus Explorations
Beyond the core pipeline, the project incorporates advanced experimental tracks to deepen algorithmic understanding:
* **Ensemble Learning:** Combining base models via **Voting, Bagging, Boosting, or Stacking** and benchmarking the ensemble against individual models on the exact same test set to analyze variance/bias reduction.
* **From-Scratch Algorithmic Implementation:** Implementing core algorithms (such as Linear or Logistic Regression via Gradient Descent) using pure `NumPy` and comparing convergence behavior and accuracy against `scikit-learn`.
* **Arabic Natural Language Processing:** Extending the text classification pipeline to handle Arabic datasets, addressing language-specific preprocessing challenges such as diacritics removal, letter normalization, and Arabic stopwords.

---

## 🛡️ Methodological Principles & Integrity
* **Authentic Preprocessing:** Every dataset is ingested in its original, raw state; all cleaning, transformation, and feature extraction steps are explicitly engineered and justified.
* **Strict Prevention of Data Leakage:** Statistics required for scaling, imputation, PCA, or vocabulary building are computed strictly from the training partition.
* **Unbiased Final Evaluation:** The test set remains completely isolated during experimentation and hyperparameter tuning, serving purely as a single-use benchmark at the end of each pipeline.
* **Deterministic Reproducibility:** Fixed random seeds (`random_state`) are enforced across all data splits and stochastic algorithms to ensure consistent, reproducible experimental outcomes.
```
` بإزالة أقسام الـ Setup والـ Usage/Launch وجدول الـ Team Members، والتركيز بشكل موسع ومفصل على وصف المشروع، أهدافه، منهجية العمل، وتفاصيل كل جزء (A, B, C, D) بناءً على ملف التعليمات.

README.md 

تم تعديل الملف ليكون عبارة عن وصف شامل ومفصل للمشروع ومنهجيته وأقسامه بدون أجزاء التسطيب أو التشغيل أو أسماء التيم، بحيث يكون واجهة تعريفية قوية للريبو في البداية.