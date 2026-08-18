# EmployeeAttirition
# Employee Attrition Prediction

A machine learning project that predicts whether an employee is likely to leave an organization based on demographic, job-related, compensation, satisfaction, and experience-related attributes.

The project uses a **Random Forest Classifier** and provides a **Gradio-based interactive interface** for making individual employee attrition predictions.

---

## 📌 Project Overview

Employee attrition is an important challenge for organizations because unexpected employee turnover can affect productivity, hiring costs, team stability, and business performance.

This project builds a binary classification model to predict the `Attrition` status of an employee:

* `0` → No attrition
* `1` → Employee attrition

## The model is trained on the IBM HR Employee Attrition dataset containing **1,470 employee records and 35 original columns**. During preprocessing, three constant/non-informative columns are removed, resulting in 32 columns before separating features and target.

## ✨ Features

* Employee attrition classification
* Exploratory data analysis
* Missing-value checking
* Duplicate-record checking
* Removal of unnecessary columns
* Numerical and categorical feature identification
* One-hot encoding of categorical features
* Train/test data splitting
* Random Forest classification
* Class balancing using `class_weight="balanced"`
* Confusion matrix evaluation
* Accuracy evaluation
* Classification report
* ROC-AUC evaluation
* Model persistence using Joblib
* Interactive prediction interface using Gradio
* Prediction probability for employee attrition

---

## 🧠 Machine Learning Workflow

The project follows this workflow:

```text
Dataset
   ↓
Data Loading
   ↓
Data Inspection
   ↓
Remove Unnecessary Columns
   ↓
Missing Value Check
   ↓
Duplicate Check
   ↓
Exploratory Data Analysis
   ↓
Separate Features & Target
   ↓
Encode Target
   ↓
One-Hot Encode Categorical Features
   ↓
Train/Test Split
   ↓
Random Forest Classifier
   ↓
Model Evaluation
   ↓
Save Model
   ↓
Gradio Prediction Interface
```

---

## 📊 Dataset

The notebook loads the dataset using:

```python
pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")
```

The original dataset contains:

* **1,470 rows**
* **35 columns**

The target variable is:

```text
Attrition
```

The target contains:

| Value | Meaning | Count |
| ----- | ------- | ----: |
| 0     | No      |  1233 |
| 1     | Yes     |   237 |

This shows that the dataset is imbalanced, with considerably fewer attrition cases than non-attrition cases.

---

## 🔍 Data Preprocessing

### 1. Removing unnecessary columns

The following columns are removed:

```python
A = A.drop(
    columns=['EmployeeCount', 'Over18', 'StandardHours']
)
```

These columns are treated as unnecessary for the prediction task.

### 2. Missing-value check

Missing values are checked using:

```python
A.isnull().sum()
```

The notebook shows zero missing values across the processed columns.

### 3. Duplicate check

Duplicate records are checked using:

```python
A.duplicated().sum()
```

The result is:

```text
0
```

indicating that no duplicate records were found.

### 4. Feature and target separation

The target is separated from the input features:

```python
x = A.drop(columns='Attrition', axis=1)
y = A['Attrition']
```

The target is then converted from categorical values to binary values:

```python
y = y.map({"No": 0, "Yes": 1})
```

### 5. Categorical feature encoding

Categorical and numerical columns are identified separately.

Categorical features include:

```text
BusinessTravel
Department
EducationField
Gender
JobRole
MaritalStatus
OverTime
```

The categorical variables are converted into numerical features using one-hot encoding:

```python
x = pd.get_dummies(x, drop_first=True)
```

---

## 📈 Exploratory Data Analysis

The notebook performs exploratory analysis using **Seaborn**, **Matplotlib**, and Pandas.

Examples include analysis and visualization of employee characteristics and their relationship with attrition, including variables such as:

* Age
* Monthly Income
* Job-related characteristics
* Satisfaction-related attributes
* Other employee demographic and employment features

For example, the notebook includes a box plot examining `MonthlyIncome` against `Attrition`.

---

## 🌲 Machine Learning Model

The project uses:

**Random Forest Classifier**

```python
RFC = RandomForestClassifier(
    random_state=42,
    class_weight="balanced"
)

RFC.fit(x_train, y_train)
```

The `class_weight="balanced"` setting is used to account for the imbalanced target distribution.

### Train/Test Split

The dataset is divided into training and testing sets using:

```python
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)
```

Therefore, 80% of the data is used for training and 20% for testing.

---

## 📊 Model Evaluation

The trained Random Forest model is evaluated using:

* Confusion Matrix
* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC

### Confusion Matrix

The resulting confusion matrix is:

```text
[[255   0]
 [ 35   4]]
```

This corresponds to:

* True Negatives: 255
* False Positives: 0
* False Negatives: 35
* True Positives: 4

### Accuracy

The model achieved:

```text
Accuracy: 0.88095
```

or approximately:

**88.10% accuracy**.

### Classification Report

The notebook reports:

```text
              precision    recall  f1-score   support

0                 0.88      1.00      0.94       255
1                 1.00      0.10      0.19        39

accuracy                              0.88       294
macro avg          0.94      0.55      0.56       294
weighted avg       0.90      0.88      0.84       294
```

The model performs strongly on the majority `No Attrition` class, but its recall for the `Attrition = 1` class is only **0.10**, meaning many actual attrition cases are missed.

### ROC-AUC

The reported ROC-AUC score is:

```text
0.749069884364002
```

approximately **0.7491**.

---

## 💾 Model Saving

After training, the Random Forest model is saved using Joblib:

```python
from joblib import dump

dump(RFC, 'employee_attrition_model.joblib')
```

The generated model file is:

```text
employee_attrition_model.joblib
```

---

## 🖥️ Gradio Interface

The notebook also contains an interactive Gradio application for making predictions.

The saved model is loaded using:

```python
model = load('employee_attrition_model.joblib')
```

The interface accepts employee information such as:

* Age
* Daily Rate
* Distance From Home
* Education
* Environment Satisfaction
* Hourly Rate
* Job Involvement
* Job Level
* Job Satisfaction
* Monthly Income
* Monthly Rate
* Number of Companies Worked
* Percent Salary Hike
* Performance Rating
* Relationship Satisfaction
* Stock Option Level
* Total Working Years
* Training Times Last Year
* Work-Life Balance
* Years at Company
* Years in Current Role
* Years Since Last Promotion
* Years With Current Manager
* Business Travel
* Department
* Education Field
* Gender
* Job Role
* Marital Status
* OverTime

The interface uses sliders, numeric inputs, and dropdowns depending on the feature type.

### Prediction Output

The model returns a result such as:

```text
Attrition: Yes (Probability: 0.XX)
```

or:

```text
Attrition: No (Probability: 0.XX)
```

The prediction probability is obtained from:

```python
model.predict_proba(df_input_processed)[:, 1]
```

---

## 🛠️ Technologies Used

| Technology                      | Purpose                          |
| ------------------------------- | -------------------------------- |
| Python                          | Core programming language        |
| Pandas                          | Data loading and manipulation    |
| NumPy                           | Numerical operations             |
| Matplotlib                      | Data visualization               |
| Seaborn                         | Statistical visualization        |
| Scikit-learn                    | Machine learning and evaluation  |
| Joblib                          | Model serialization              |
| Gradio                          | Interactive prediction interface |
| Jupyter Notebook / Google Colab | Development environment          |

The notebook imports Pandas, NumPy, Seaborn, Matplotlib, Scikit-learn's Random Forest and evaluation utilities.

---

## 📦 Installation

Install the required Python packages:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib gradio
```

For Jupyter Notebook:

```python
!pip install pandas numpy matplotlib seaborn scikit-learn joblib gradio
```

---

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd <project-directory>
```

### 2. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib gradio
```

### 3. Add the dataset

Place the dataset file in the expected project location:

```text
WA_Fn-UseC_-HR-Employee-Attrition.csv
```

The notebook currently references the Google Colab path:

```text
/content/WA_Fn-UseC_-HR-Employee-Attrition.csv
```

so the path should be updated if running locally.

### 4. Run the notebook

Open:

```text
EmployeeAttrition (1).ipynb
```

in Jupyter Notebook, JupyterLab, or Google Colab and execute the cells in order.

### 5. Generate the model

Run the model-training section to create:

```text
employee_attrition_model.joblib
```

### 6. Launch the prediction interface

Run the Gradio section.

The notebook launches the interface using:

```python
iface.launch(debug=True)
```

---

## 📁 Suggested Project Structure

```text
Employee-Attrition-Prediction/
│
├── EmployeeAttrition.ipynb
├── WA_Fn-UseC_-HR-Employee-Attrition.csv
├── employee_attrition_model.joblib
├── README.md
└── requirements.txt
```

### `requirements.txt`

```text
pandas
numpy
matplotlib
seaborn
scikit-learn
joblib
gradio
```

---

## ⚠️ Important Notes

### EmployeeNumber preprocessing inconsistency

There is an implementation inconsistency in the notebook.

During the EDA/preprocessing stage, `EmployeeNumber` is explicitly removed with:

```python
A.drop("EmployeeNumber", axis=1, inplace=True)
```

because it is considered to have no meaningful predictive information.

However, the later Gradio implementation reconstructs the input features from the original dataset and includes `EmployeeNumber` in the prediction function and UI.

Before deploying the project as a production application, the preprocessing used during training and inference should be made identical.

---

## 📌 Current Model Performance

| Metric           |     Result |
| ---------------- | ---------: |
| Accuracy         | **88.10%** |
| ROC-AUC          | **74.91%** |
| Class 0 Recall   |   **1.00** |
| Class 1 Recall   |   **0.10** |
| Class 1 F1-score |   **0.19** |

Although the overall accuracy is approximately 88%, the low recall for the attrition class indicates that the model currently misses a substantial number of employees who actually leave. Therefore, **accuracy alone should not be used as the primary indicator of model quality for this problem**.

---

## 🔮 Future Improvements

Possible improvements include:

* Handling class imbalance more effectively
* Hyperparameter tuning for Random Forest
* Comparing Random Forest with Logistic Regression, XGBoost, Gradient Boosting, and other classifiers
* Optimizing specifically for attrition-class recall
* Feature selection
* Cross-validation
* Threshold optimization
* Saving the complete preprocessing pipeline along with the model
* Removing identifier-based features such as `EmployeeNumber`
* Adding feature-importance visualization
* Improving the Gradio UI
* Deploying the application as a web service
* Adding model monitoring and performance tracking

---

## 🎯 Project Objective

The primary objective of this project is to demonstrate an end-to-end machine learning workflow for employee attrition prediction—from raw HR data preprocessing and exploratory analysis to model training, evaluation, model persistence, and interactive prediction.

---

## 👨‍💻 Project Status

**Status:** Completed ML prototype with interactive prediction interface.

**Model:** Random Forest Classifier

**Interface:** Gradio

**Prediction Type:** Binary Classification

**Target:** Employee Attrition (`Yes` / `No`)

