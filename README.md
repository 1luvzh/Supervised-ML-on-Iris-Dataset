# Final Project 1 — Supervised Learning
## Variant 51 — Iris Flower Species

### Objective and dataset
The objective is to predict whether an iris flower belongs to the Setosa species (class 1) or another species (class 0). Each observation represents one flower. The real Iris dataset contains 150 observations: 50 Setosa and 100 Non-Setosa flowers. The four numerical features are sepal length, sepal width, petal length and petal width, measured in centimeters.

**Source:** [Scikit-learn Iris Dataset (UCI benchmark)](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html).

### Data inspection and exploratory analysis
The original dataset has no missing values. A random mask with a 3% missingness probability (seed 42) introduced 20 missing measurements out of 600 (3.33%): 8 in sepal length, 4 in sepal width, 3 in petal length and 5 in petal width. The class proportions are 66.7% Non-Setosa and 33.3% Setosa.

The histograms show that sepal length ranges from 4.3 to 7.9 cm, sepal width is concentrated near 3 cm, and the petal length and petal width distributions show distinct groups, suggesting useful classification features.

### Preprocessing and methodology
The data were split into 120 training and 30 test observations using a stratified 80/20 split. Median imputation and standardization were fitted inside pipelines, avoiding data leakage. Logistic Regression provides an interpretable linear baseline, while Random Forest can capture nonlinear relationships. Both models were compared on the same three stratified cross-validation folds using training data only and the F1-score for class 1.

### Model comparison

| Model | Mean CV F1 | Standard deviation |
|---|---:|---:|
| Logistic Regression | 1.0000 | 0.0000 |
| Random Forest | 0.9867 | 0.0189 |

Logistic Regression was selected because it had the higher mean cross-validation F1-score.

### Held-out test results

| Metric | Value |
|---|---:|
| Accuracy | 1.00 |
| Precision (class 1) | 1.00 |
| Recall (class 1) | 1.00 |
| F1-score (class 1) | 1.00 |
| ROC-AUC | 1.0000 |

The confusion matrix contains 20 true negatives, 10 true positives, 0 false positives and 0 false negatives. All 30 test observations were classified correctly.

### Feature importance
The standardized Logistic Regression coefficients show that petal width and petal length have the largest absolute coefficients. Smaller petals are associated with higher predicted Setosa probability, holding the other features constant. The coefficients describe associations, not causation.

### Prediction for a new observation
A hypothetical flower with measurements [5.2, 3.6, 1.3, 0.3] cm was predicted as Setosa (class 1), with a model probability of 0.9873 (98.73%). This exact feature combination is not present in the original dataset. It is an illustrative prediction, not independent validation.

### Decision threshold and error costs
The default probability threshold of 0.5 was used; its optimality was not established. A lower threshold may reduce false negatives at the cost of more false positives. A false positive incorrectly identifies another species as Setosa, while a false negative misses a Setosa flower. For a botanical screening task that prioritizes finding Setosa specimens, false negatives may be more costly; the actual costs depend on the application.

### Conclusion, limitations and improvement
Logistic Regression performed very well on the held-out binary Iris classification task. The dataset is small, Setosa is relatively easy to separate from the other species, and the simulated missingness may not reflect real measurement problems. Perfect results on this test set do not guarantee perfect performance on future observations. Future work should extend the task to three-species classification and validate the model on independent data. Random seed 42 supports reproducibility.
