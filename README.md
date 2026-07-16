# BankSim Fraud Detection Project 

This project aims to detect fraudulent bank transactions using the **BankSim** dataset (obtained via Kagglehub). The dataset contains synthetically generated transaction records that mimic real-world banking behaviors, characterized by a severe class imbalance between legitimate and fraudulent transactions.

---

##  1. Data Collection and Tool Installation
- **Data Source:** Synthetically generated banking transaction data downloaded automatically via `kagglehub` from `ealaxi/banksim1`.
- **Primary Tools & Libraries:** 
  - `pandas`, `numpy` for data manipulation.
  - `imbalanced-learn (SMOTE)` for handling class imbalance.
  - `seaborn`, `matplotlib` for data visualization.
  - `scikit-learn`, `xgboost`, `lightgbm` for predictive modeling.

---

##  2. Data Visualization and Problem Understanding

### Core Analysis:
1. **Problem Type:** Binary Classification (0: Legitimate transaction, 1: Fraudulent transaction).
2. **Class Imbalance:** Legitimate transactions significantly outnumber fraudulent ones (587,443 Non-Fraudulent vs. 7,200 Fraudulent).
3. **Feature Assessment:**
   - `zipcodeOri` and `zipMerchant` contain single unique values and provide no predictive pattern, so they were excluded.
   - `customer` and `merchant` act as high-cardinality IDs, handled later using frequency encoding.
   - **Transaction Amount:** Fraudulent transactions exhibit a vastly higher average value ($ pprox 530.93$) compared to legitimate ones ($ pprox 31.85$). A log transformation (`np.log1p`) was applied to reduce skewness.
   - **Categories & Demographics:** Specific categories (like `travel` and `leisure`) along with demographic attributes (`gender`, `age`) show distinctly higher fraud rates, making them critical indicators.

---

## ⚙️ 3. Data Preprocessing
- **Train-Test Split:** The dataset was split into an 80/20 train-test ratio using stratified sampling to preserve the target class distribution.
- **High-Cardinality Categorical Encoding:** Frequency encoding was applied to `customer` and `merchant` identifiers learned strictly from the training set.
- **Low-Cardinality Categorical Encoding:** One-Hot Encoding was leveraged for `category`, `age`, and `gender`.
- **Handling Class Imbalance:** SMOTE (Synthetic Minority Over-sampling Technique) was used to balance the target distribution up to a 10% minority ratio, preventing severe model overfitting.
- **Scaling & Dimensionality Reduction:** Features were scaled using `RobustScaler` to tolerate heavy transaction outliers, followed by Principal Component Analysis (PCA) to reduce the dimensionality space down to 16 components.

---

##  4. Predictive Modeling and Evaluation

Various machine learning algorithms were trained and evaluated. Below is the comprehensive benchmark of model performances on the test set:

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Decision Tree** | 99.62% | 89.47% | 77.85% | 83.25% |
| **XGBoost Classifier** | **99.63%** | 85.57% | 83.19% | **84.37%** |
| **Random Forest** | 99.53% | 77.22% | **86.39%** | 81.55% |
| **LightGBM** | 99.60% | 83.03% | 84.58% | 83.80% |
| **K-Nearest Neighbors** | 99.18% | 61.33% | 88.13% | 72.33% |
| **Logistic Regression** | 98.78% | 49.72% | 80.97% | 61.61% |

### Key Takeaways:
- **XGBoost Classifier** achieved the highest overall **F1-score (84.37%)** and **Accuracy (99.63%)**, making it the most balanced model for this deployment.
- **Random Forest** and **KNN** provide the highest **Recall** rates, which is ideal if the business objective prioritizes catching as many frauds as possible at the expense of a few more false alarms.

---

## 🚀 5. Deployment and Monitoring
- All experiments were safely developed and evaluated within a Google Colab notebook environment.
- Strict data-leakage boundaries were maintained by fitting encoders, scalers, and SMOTE exclusively on the training split.
- Future deployment steps will involve wrapping the pipeline into a production framework, continuous drift monitoring of transaction volumes, and periodic retraining on new financial patterns.
