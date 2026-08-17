# Machine Learning Assignment 2 - Classification Dashboard

## a. Problem Statement
The objective of this project is to implement, evaluate, and compare multiple supervised Machine Learning classification algorithms on a high-dimensional diagnostic dataset. The task is binary classification: determining whether a tumor is malignant (0) or benign (1) based on cell nucleus features extracted from digitized images.

## b. Dataset Description
- **Dataset Name**: UCI Breast Cancer Wisconsin (Diagnostic) Dataset
- **Number of Instances**: 569 instances
- **Number of Features**: 30 continuous features (mean, standard error, and worst values for radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension)
- **Target Variable**: `target` (0 = Malignant, 1 = Benign)

## c. GitHub Repository Link
`https://github.com/Deepthiappasani/ml-assignment-2`

## d. Models Used & Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Logistic Regression | 0.9825 | 0.9954 | 0.9861 | 0.9861 | 0.9861 | 0.9623 |
| Decision Tree | 0.9123 | 0.9157 | 0.9559 | 0.9028 | 0.9286 | 0.8174 |
| kNN | 0.9561 | 0.9788 | 0.9589 | 0.9722 | 0.9655 | 0.9054 |
| Naive Bayes | 0.9386 | 0.9878 | 0.9452 | 0.9583 | 0.9517 | 0.8676 |
| Random Forest (Ensemble) | 0.9561 | 0.9937 | 0.9589 | 0.9722 | 0.9655 | 0.9054 |
| Gradient Boosting | 0.9561 | 0.9907 | 0.9467 | 0.9861 | 0.9660 | 0.9058 |

### Model Performance Observations
- **Logistic Regression**: Outperformed all models across every metric after feature scaling, achieving the highest accuracy (0.9825), AUC (0.9954), F1 score (0.9861), and MCC (0.9623). Linear boundaries worked exceptionally well on this dataset.
- **Decision Tree**: Recorded the lowest overall performance with an accuracy of 0.9123 and MCC of 0.8174, indicating a higher vulnerability to overfitting on training split boundaries.
- **kNN**: Delivered strong classification performance (0.9561 Accuracy, 0.9655 F1) after feature scaling, matching Random Forest across most discrete performance metrics.
- **Naive Bayes**: Exhibited an impressive AUC of 0.9878 and F1 of 0.9517, though overall accuracy (0.9386) was slightly constrained by feature conditional independence assumptions.
- **Random Forest (Ensemble)**: Showed high stability with an AUC of 0.9937, Accuracy of 0.9561, and F1 of 0.9655, drastically improving over the single Decision Tree.
- **Gradient Boosting**: Performed competitively with an AUC of 0.9907, an elevated Recall of 0.9861, and an MCC of 0.9058 through sequential error-correcting iterations.

### Overall Winner
**Logistic Regression** is the overall winner for this dataset, dominating all metrics with an **MCC of 0.9623** and an **AUC of 0.9954**.

Streamlit: `https://ml-assignment-2-nxovvpmfdjwf7wvizdhkbh.streamlit.app`
