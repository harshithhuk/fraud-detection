# 💳 Credit Card Fraud Detection
### Handling Imbalanced Data with Machine Learning

**Author:** Harshith Pabbathi | MSc Data Science, Northumbria University  
**GitHub:** [harshithhuk](https://github.com/harshithhuk)

---

## 📌 Overview

Credit card fraud is a critical real-world ML problem where only **~0.17% of transactions are fraudulent**. This extreme class imbalance causes standard models to fail — they predict "not fraud" every time and achieve 99.8% accuracy while catching **zero** fraud cases.

This project demonstrates the complete data science pipeline for imbalanced classification.

---

## 🧠 Data Science Concepts Covered

| Concept | Implementation |
|---------|---------------|
| Exploratory Data Analysis | Class distribution, feature distributions, correlation heatmap |
| Imbalanced data handling | SMOTE, Random Undersampling, SMOTETomek, Class Weights |
| Feature engineering | StandardScaler on Amount & Time, PCA feature analysis |
| Machine learning | Logistic Regression, Random Forest, XGBoost |
| Model evaluation | Precision, Recall, F1, ROC-AUC, **PR-AUC** |
| Threshold tuning | Optimising the decision boundary beyond default 0.5 |
| Feature importance | Gini impurity-based ranking from Random Forest |

---

## 📊 Key Results

> ⭐ **PR-AUC is the correct metric for imbalanced data** — not accuracy.

| Model | Precision | Recall | F1 | PR-AUC |
|-------|-----------|--------|----|--------|
| LR Baseline | Low | Very low | Low | Low |
| LR + Class Weights | Medium | High | Medium | Medium |
| LR + SMOTE | Medium | High | Medium | Medium |
| Random Forest | High | High | High | High |
| RF + SMOTE | High | High | **Best** | High |
| **XGBoost** | **High** | **High** | **High** | **Best** |

---

## 📁 Project Structure

```
fraud-detection/
├── fraud_detection.ipynb   # Complete Jupyter notebook
├── requirements.txt        # Python dependencies
├── README.md               # This file
└── creditcard.csv          # Dataset (download from Kaggle — not included)
```

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/harshithhuk/fraud-detection.git
cd fraud-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Get the dataset
Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in the project folder.

> **No Kaggle account?** The notebook automatically generates synthetic data with similar statistical properties so you can run everything without the real dataset.

### 4. Run the notebook
```bash
jupyter notebook fraud_detection.ipynb
```

---

## 📦 Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
imbalanced-learn
xgboost
jupyter
```

---

## 💡 Key Learnings

1. **Accuracy is misleading** — 99.83% accuracy predicting all "legitimate" catches zero fraud
2. **SMOTE boosts recall** — synthesising minority class samples helps the model learn fraud patterns
3. **Class weights are a quick win** — `class_weight='balanced'` requires no data changes
4. **Threshold tuning matters** — default 0.5 is almost never optimal for fraud detection
5. **PR-AUC is the gold standard** — for imbalanced binary classification problems

---

## 📈 Visualisations Generated

The notebook produces 8 publication-quality charts saved as PNG files:
- Class imbalance analysis
- Feature distributions by class
- Correlation heatmap
- Resampling strategy comparison
- Model performance comparison
- Confusion matrix + PR curve + ROC curve
- Threshold tuning analysis
- Feature importance ranking

---

## 🔗 Related Projects

- [NHS Waiting Times Tracker](https://github.com/harshithhuk/NHS-Waiting-List) — civic data visualisation
- [NLP Sentiment Dashboard](https://github.com/harshithhuk/sentiment-dashboard) — text analytics
- [UK Job Market Dashboard](https://github.com/harshithhuk/uk-job-dashboard) — labour market analysis

---

## 📄 Dataset

Kaggle: [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)  
284,807 transactions · 492 fraud cases · 28 anonymised PCA features + Amount + Time  
Source: Machine Learning Group, Université Libre de Bruxelles

---

## 📄 Licence
MIT
