# ML-Assignment-2
# ML Assignment 2 – Cardiovascular Disease Classification

**Name:** Jofin Victor  **Student ID:** 2026CT05065
**Programme:** M.Tech (AIML/DSE) – Machine Learning, BITS Pilani WILP

## 1. Problem Statement
Predict whether a patient has heart disease (`target` = 1) or not (`target` = 0) from routine clinical measurements (age, blood pressure, cholesterol, ECG result, maximum heart rate, etc.). This is a **binary classification** problem. Five classification models are implemented on the same dataset and compared using Accuracy, AUC, Precision, Recall, F1 score and Matthews Correlation Coefficient (MCC).

## 2. Dataset Description
- **Source:** Cardiovascular Disease Dataset (Kaggle) – file `Cardiovascular_Disease_Dataset.csv`.
- **Size:** 1,000 instances, 13 columns + target. `patientid` is an identifier and is dropped, leaving **12 input features**.
- **Why chosen:** a real, high-impact medical classification task with a mix of numeric and categorical features, a hidden missing-value problem and a mild class imbalance.
- **Target:** `target` (1 = heart disease present, 0 = absent).

| Feature | Description | Type |
|---|---|---|
| age | Age in years | Numeric |
| gender | 0 = female, 1 = male | Binary |
| chestpain | Chest pain type (0–3) | Categorical (nominal) |
| restingBP | Resting blood pressure (mm Hg) | Numeric |
| serumcholestrol | Serum cholesterol (mg/dl) | Numeric |
| fastingbloodsugar | Fasting blood sugar > 120 mg/dl | Binary |
| restingrelectro | Resting ECG result (0–2) | Categorical (nominal) |
| maxheartrate | Maximum heart rate achieved | Numeric |
| exerciseangia | Exercise-induced angina | Binary |
| oldpeak | ST depression induced by exercise | Numeric |
| slope | Slope of peak-exercise ST segment (0–3) | Categorical (nominal) |
| noofmajorvessels | Number of major vessels (0–3) | Ordinal |

**Class distribution:** 580 positive (58%) vs 420 negative (42%), an imbalance ratio of 1.38 : 1 (mild). A stratified split keeps this ratio in both train and test sets, and AUC / MCC are reported along with accuracy.

![Class distribution](outputs/class_distribution.png)

### Preprocessing
- **Missing values:** no blank cells, but 53 rows (5.3%) have `serumcholestrol = 0`, which is physiologically impossible. These are converted to missing and imputed with the **median of the training data**.
- **Duplicates:** checked, none found (duplicates would be dropped).
- **Encoding:** `chestpain`, `restingrelectro` and `slope` are one-hot encoded; binary features and `noofmajorvessels` (ordinal 0–3) are kept as they are.
- **Scaling:** `StandardScaler` on the numeric features (age, restingBP, serumcholestrol, maxheartrate, oldpeak).
- **Split:** 80:20 train–test (800 / 200 rows), stratified on the target, `random_state = 42`.
- **No leakage:** the whole preprocessing is inside an sklearn `Pipeline` with each model, so it is fitted on the training data only.

## 3. GitHub Repository Link
https://github.com/2026ct05065-dot/ML-Assignment-2

Repository contents:
```
ML_Assignment_2_Cardiovascular.ipynb   # complete source code
requirements.txt
README.md
Cardiovascular_Disease_Dataset.csv     # original dataset
test_data.csv                          # 20% test set used in the experiments
outputs/                               # charts and model_comparison.csv
```

### Execution instructions
```bash
pip install -r requirements.txt
jupyter notebook ML_Assignment_2_Cardiovascular.ipynb   # then Run All
```
On Google Colab / BITS Virtual Lab: upload the notebook, run all cells and upload `Cardiovascular_Disease_Dataset.csv` when prompted (or keep it in the same folder). Charts and result files are written to `outputs/` and `test_data.csv` is created in the working folder.

## 4. Models Used

| Model | Configuration |
|---|---|
| Logistic Regression | `max_iter=1000`, L2 penalty, C=1.0 |
| Decision Tree | `max_depth=5`, `min_samples_leaf=5` |
| K-Nearest Neighbors | `n_neighbors=5` (on scaled features) |
| Naive Bayes (Gaussian) | defaults (`var_smoothing=1e-9`) |
| Random Forest (ensemble) | `n_estimators=200`, `min_samples_leaf=2` |

All models use `random_state = 42` where applicable and are evaluated on the same 200-row test set. Precision, Recall and F1 are for the positive class (1); AUC uses predicted probabilities.

### Comparison table

| Model | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9750 | 0.9979 | 0.9744 | 0.9828 | 0.9785 | 0.9487 |
| Decision Tree | 0.9650 | 0.9971 | 0.9504 | 0.9914 | 0.9705 | 0.9288 |
| KNN | 0.9300 | 0.9828 | 0.9474 | 0.9310 | 0.9391 | 0.8570 |
| Naive Bayes (Gaussian) | 0.9600 | 0.9944 | 0.9655 | 0.9655 | 0.9655 | 0.9179 |
| Random Forest | **0.9850** | **0.9995** | **0.9829** | **0.9914** | **0.9871** | **0.9692** |

(Best value per metric in bold; Decision Tree ties Random Forest on Recall.)

### Visualisations

![Metrics comparison](outputs/metrics_comparison_bar.png)

![Individual metrics](outputs/metrics_individual.png)

![Metrics heatmap](outputs/metrics_heatmap.png)

![ROC curves](outputs/roc_curves.png)

![Confusion matrices](outputs/confusion_matrices.png)

### Observations on model performance
Error counts are read from the confusion matrices on the 200-row test set (116 positive, 84 negative).

| Model | Observation |
|---|---|
| Logistic Regression | Second-best model (Acc 0.975, AUC 0.998, MCC 0.949) with only 5 errors (2 missed patients, 3 false alarms). The strong result of a linear model shows the classes are almost linearly separable after scaling and encoding. It is fast, interpretable and a strong baseline. |
| Decision Tree | Highest recall (0.991, tied with Random Forest; only 1 of 116 patients missed) but lower precision (0.950, 6 false positives). Limiting depth to 5 controlled over-fitting, yet a single tree is less stable than an ensemble. Very easy to explain as if-then rules. |
| KNN | Weakest model on every metric (Acc 0.930, AUC 0.983, MCC 0.857) and misses the most patients (8). Distance-based methods suffer when one-hot encoding raises the dimensionality to 20 features, and results depend on k and on feature scaling. The high AUC shows it still ranks patients reasonably well. |
| Naive Bayes | Good despite its independence and Gaussian assumptions (Acc 0.960, AUC 0.994, MCC 0.918). Precision and recall are equal (0.966), so it is the most evenly balanced model. The one-hot and binary features and correlated predictors violate its assumptions and cost it some accuracy. |
| Random Forest | Best model: highest Accuracy (0.985), AUC (0.9995), Precision (0.983), F1 (0.987) and MCC (0.969), and tied-best Recall (0.991), with only 3 errors out of 200. Averaging many trees reduces variance and captures non-linear feature interactions. |

**Overall:** ranking by MCC is Random Forest > Logistic Regression > Decision Tree > Naive Bayes > KNN. All models reach AUC > 0.98, so the clinical features are strongly predictive. MCC is the most reliable single metric here because it uses all four confusion-matrix cells and is robust to the mild 58:42 imbalance. In a medical setting recall matters most (a missed patient costs more than a false alarm), and Random Forest and Decision Tree are best on it. With only 200 test rows, one or two predictions move the metrics noticeably, so small gaps between the top models should not be over-interpreted.
