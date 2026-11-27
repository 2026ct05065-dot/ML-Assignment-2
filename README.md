# ML Assignment 2 – Cardiovascular Disease Classification

**Name:** Jofin Victor  **Student ID:** 2026CT05065
**Programme:** M.Tech (AIML/DSE) – Machine Learning, BITS Pilani WILP

## 1. Problem Statement
The goal is to predict whether a patient has heart disease (`target` = 1) or not (`target` = 0) using basic clinical measurements such as age, blood pressure, cholesterol, ECG result and maximum heart rate. It is a **binary classification** problem. I trained five classification models on the same dataset and compared them using Accuracy, AUC, Precision, Recall, F1 score and Matthews Correlation Coefficient (MCC).

## 2. Dataset Description
- **Source:** Cardiovascular Disease Dataset (Kaggle) – file `Cardiovascular_Disease_Dataset.csv`.
- **Size:** 1,000 instances, 13 columns + target. `patientid` is an identifier and is dropped, leaving **12 input features**.
- **Why I chose it:** it is a real medical problem where a wrong prediction matters. It also has a mix of numeric and categorical features, some hidden missing values and a small class imbalance, so there was real preprocessing to do.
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

**Class distribution:** 580 positive (58%) vs 420 negative (42%), an imbalance ratio of 1.38 : 1 (mild). I used a stratified split so the train and test sets keep the same ratio, and I report AUC and MCC along with accuracy because accuracy alone can hide imbalance.

![Class distribution](outputs/class_distribution.png)

### Preprocessing
- **Missing values:** there are no blank cells, but 53 rows (5.3%) have `serumcholestrol = 0`, which cannot be a real reading. I treated these as missing and filled them with the **median of the training data**.
- **Duplicates:** I checked and found none. Any duplicates would have been dropped.
- **Encoding:** `chestpain`, `restingrelectro` and `slope` are one-hot encoded. The binary columns and `noofmajorvessels` (0 to 3, already ordered) are left as they are.
- **Scaling:** `StandardScaler` is applied to the numeric features (age, restingBP, serumcholestrol, maxheartrate, oldpeak).
- **Split:** 80:20 train-test split (800 and 200 rows), stratified on the target, with `random_state = 42`.
- **No data leakage:** the preprocessing is part of an sklearn `Pipeline` together with each model, so it is fitted only on the training data and just applied to the test data.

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
On Google Colab or the BITS Virtual Lab, upload the notebook, click Run all, and upload `Cardiovascular_Disease_Dataset.csv` when it asks (or keep the file in the same folder). The charts and result files are saved in `outputs/`, and `test_data.csv` is created in the working folder.

## 4. Models Used

| Model | Configuration |
|---|---|
| Logistic Regression | `max_iter=1000`, L2 penalty, C=1.0 |
| Decision Tree | `max_depth=5`, `min_samples_leaf=5` |
| K-Nearest Neighbors | `n_neighbors=5` (on scaled features) |
| Naive Bayes (Gaussian) | defaults (`var_smoothing=1e-9`) |
| Random Forest (ensemble) | `n_estimators=200`, `min_samples_leaf=2` |

All models use `random_state = 42` where it applies and are tested on the same 200-row test set. Precision, Recall and F1 are calculated for the positive class (1), and AUC is calculated from the predicted probabilities.

### Comparison table

| Model | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9750 | 0.9979 | 0.9744 | 0.9828 | 0.9785 | 0.9487 |
| Decision Tree | 0.9650 | 0.9971 | 0.9504 | 0.9914 | 0.9705 | 0.9288 |
| KNN | 0.9300 | 0.9828 | 0.9474 | 0.9310 | 0.9391 | 0.8570 |
| Naive Bayes (Gaussian) | 0.9600 | 0.9944 | 0.9655 | 0.9655 | 0.9655 | 0.9179 |
| Random Forest | **0.9850** | **0.9995** | **0.9829** | **0.9914** | **0.9871** | **0.9692** |

(Best value in each column is in bold. The Decision Tree ties with Random Forest on Recall.)

### Visualisations

![Metrics comparison](outputs/metrics_comparison_bar.png)

![Individual metrics](outputs/metrics_individual.png)

![Metrics heatmap](outputs/metrics_heatmap.png)

![ROC curves](outputs/roc_curves.png)

![Confusion matrices](outputs/confusion_matrices.png)

### Observations on model performance
The error counts below come from the confusion matrices on the 200-row test set (116 patients with disease and 84 without).

| Model | Observation |
|---|---|
| Logistic Regression | Second best overall (Accuracy 0.975, AUC 0.998, MCC 0.949). It made only 5 mistakes: 2 patients missed and 3 false alarms. It is surprising that a simple linear model does this well, which tells me the two classes are almost separable once the data is scaled and encoded. |
| Decision Tree | It has the joint highest recall (0.991) and missed only 1 of 116 patients, but its precision is lower (0.950) because of 6 false positives. Limiting the depth to 5 stopped it from overfitting. A single tree can change a lot with small changes in data, so it is less reliable than the forest. |
| KNN | The weakest model on every metric (Accuracy 0.930, AUC 0.983, MCC 0.857), and it missed the most patients (8). After one-hot encoding there are 20 features, and distance-based methods tend to struggle as the number of features grows. Its AUC is still high, so it ranks patients fairly well even though its final yes/no predictions are less accurate. |
| Naive Bayes | It does well even though its assumptions (independent, normally distributed features) are not really true for this data (Accuracy 0.960, AUC 0.994, MCC 0.918). Precision and recall are both 0.966, with 4 false positives and 4 misses, so it is the most evenly balanced model. |
| Random Forest | The best model. It has the highest Accuracy (0.985), AUC (0.9995), Precision (0.983), F1 (0.987) and MCC (0.969), and it shares the best Recall (0.991). It made just 3 mistakes out of 200. Combining many trees makes it more stable than a single tree and lets it pick up non-linear patterns. |

**Summary:** Ranked by MCC, the order is Random Forest, Logistic Regression, Decision Tree, Naive Bayes and KNN. Every model reached an AUC above 0.98, so the features clearly carry a strong signal for heart disease. I treated MCC as the most useful single number here because it uses all four parts of the confusion matrix and is not misled by the 58:42 class split. For a medical problem, recall matters most since missing a sick patient is worse than a false alarm, and Random Forest and Decision Tree are the best on that. One caution is that the test set has only 200 rows, so one or two different predictions can shift the scores. The small gaps between the top three models should therefore not be read too strongly.
