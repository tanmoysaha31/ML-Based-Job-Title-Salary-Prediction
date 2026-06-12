<div align="center">
  <h1>🚀 AI-Powered Global Job Market & Salary Predictor</h1>
  <p><i>An End-to-End Machine Learning Pipeline for Advanced Career Analytics</i></p>

  ![Python](https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python)
  ![Pandas](https://img.shields.io/badge/Pandas-Data_Manipulation-150458?style=for-the-badge&logo=pandas)
  ![Scikit-Learn](https://img.shields.io/badge/Scikit_Learn-Machine_Learning-F7931E?style=for-the-badge&logo=scikit-learn)
  ![XGBoost](https://img.shields.io/badge/XGBoost-Gradient_Boosting-blue?style=for-the-badge)
  ![Status](https://img.shields.io/badge/Status-Active_Development-brightgreen?style=for-the-badge)
</div>

---

## 📖 Project Overview

The AI-Powered Job Market & Salary Predictor is a comprehensive machine learning project designed to extract actionable insights from unstructured job market data. By aggregating **45,000+ real-world industry records** from 2024–2025, this project tackles two complex challenges:

1. **Salary Prediction (Regression):** Estimating average salaries in USD based on candidate experience, company metrics, and technical requirements.
2. **Job Title Prediction (Multi-Class Classification):** Categorizing complex, overlapping AI and Data Science job roles based on unstructured skill descriptions and metadata.

This repository demonstrates production-ready data handling, custom ensemble methodologies, and robust NLP integration for unstructured data parsing.

---

## 🧠 Technical Architecture & Pipeline

### 1. Data Ingestion & Cleaning
* **Data Sources:** Merged multiple comprehensive datasets including the *Global AI Job Market & Salary Trends 2025* via `kagglehub`.
* **Feature Engineering:** Extracted temporal features like `days_to_deadline` from raw `posting_date` and `application_deadline` timestamps.
* **Dimensionality Reduction:** Dropped heavily missing columns (e.g., `salary_local`) and highly granular unique identifiers to prevent model overfitting.

### 2. Advanced Preprocessing
To handle the vast mix of continuous, categorical, and text data, modular pipelines were engineered using Scikit-Learn's `ColumnTransformer`:
* **For Tree-Based Models:** Applied `LabelEncoder` for complex categorical topologies and `CountVectorizer` to tokenize the `required_skills` corpus.
* **For Linear Models:** Utilized `OneHotEncoder` alongside `TfidfVectorizer` (Term Frequency-Inverse Document Frequency) to evaluate the relative importance of specific technical skills.

### 3. Model Engineering & Custom Ensembles
* Evaluated baseline linear models against advanced non-linear and tree-based algorithms.
* Implemented a **Custom Ensemble Strategy** (`predict_and_average`) that aggregates outputs from top-performing models (Random Forest, XGBoost, Decision Trees, and tuned Neural Networks) to minimize variance and maximize predictive stability.

---

## 📊 Model Evaluation & Accuracy Metrics

### Salary Prediction (Regression Task)
Tree-based algorithms significantly outperformed linear models due to the non-linear relationship between specific high-value skills and compensation.

| Model Architecture | MAE (USD) | RMSE (USD) | $R^2$ Score |
| :--- | :--- | :--- | :--- |
| **Random Forest (Tuned)** | **$15,288.76** | **$21,332.89** | **0.88** |
| **XGBoost** | $17,006.56 | $23,197.24 | 0.87 |
| **Random Forest (Base)** | $17,337.70 | $23,751.93 | 0.86 |
| **Linear / Ridge / Lasso** | ~$19,325.00 | ~$26,145.00 | 0.83 |

### Job Title Prediction (Classification Task)
* **Logistic Regression Baseline:** Achieved a baseline accuracy of **0.05 (5%)** across hundreds of highly overlapping class targets. 
* *Insight:* Job titles in the current AI landscape are highly subjective. Traditional linear classification struggles with semantic overlap (e.g., "AI Specialist" vs. "AI Software Engineer"). This establishes a strong use case for implementing deep learning in future iterations.

---

## 💻 Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/tanmoysaha31/ML-Based-Job-Title-Salary-Prediction-.git 
   cd ML-Based-Job-Title-Salary-Prediction-

## 🚀 Future Roadmap & Improvements

To evolve this repository from an academic prototype into a production-grade application, the following updates are planned:

* **High-Fidelity Front-End Integration:** Develop a responsive, full-stack web application using the **MERN stack** (MongoDB, Express, React, Node.js) to allow users to input their resumes and receive real-time salary projections.
* **LLM & Neurosymbolic Integration:** Replace the baseline Logistic Regression classifier with an **Attention-Grounded Large Language Model (LLM)** to drastically improve the multi-class job title prediction accuracy by better understanding semantic skill relationships.
* **Model Serialization:** Persist the fitted `ColumnTransformer`, `TfidfVectorizer`, and XGBoost components using `joblib` for rapid inference APIs.

---