# ❤️ Heart Disease Prediction using Machine Learning

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Deployed-red)
![License](https://img.shields.io/badge/License-MIT-green.svg)

An end-to-end Machine Learning web application that predicts the likelihood of heart disease based on a patient's clinical information. This project demonstrates the complete machine learning workflow—from data preprocessing and model training to deployment using Streamlit Community Cloud.

---

## 🌐 Live Demo

🔗 **Streamlit App:**  
**(Add your Streamlit Live URL here after deployment)**

Example:

https://heart-disease-prediction.streamlit.app

---

## 📌 Project Overview

Heart disease is one of the leading causes of death worldwide. Early prediction can assist healthcare professionals in making timely decisions.

This application uses a trained Machine Learning model to predict whether a patient is likely to have heart disease based on several medical parameters.

The project covers the complete Machine Learning lifecycle:

- Data Analysis
- Exploratory Data Analysis (EDA)
- Data Preprocessing
- Feature Scaling
- Model Training
- Model Evaluation
- Model Serialization (.pkl)
- Web App Development with Streamlit
- GitHub Version Control
- Cloud Deployment

---

## 🎯 Problem Statement

Predict whether a patient has heart disease using clinical and medical attributes.

**Target Variable**

| Value | Meaning |
|--------|----------|
| 1 | Heart Disease |
| 0 | No Heart Disease |

---

## 📊 Dataset Information

**Dataset Name**

Heart Disease Dataset

**Number of Records**

303 Patients

**Number of Features**

13 Input Features

**Target**

Binary Classification

---

## 📋 Features Used

| Feature | Description |
|----------|-------------|
| age | Age |
| sex | Gender |
| cp | Chest Pain Type |
| trestbps | Resting Blood Pressure |
| chol | Serum Cholesterol |
| fbs | Fasting Blood Sugar |
| restecg | Resting ECG Results |
| thalach | Maximum Heart Rate Achieved |
| exang | Exercise-Induced Angina |
| oldpeak | ST Depression |
| slope | Slope of Peak Exercise ST Segment |
| ca | Number of Major Vessels |
| thal | Thalassemia |
| target | Heart Disease |

---

# 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Matplotlib
- Seaborn
- Streamlit
- Pickle
- Git
- GitHub

---

# 📈 Machine Learning Workflow

```
Dataset
      │
      ▼
Exploratory Data Analysis
      │
      ▼
Data Cleaning
      │
      ▼
Feature Scaling
      │
      ▼
Train-Test Split
      │
      ▼
Train Multiple Models
      │
      ▼
Model Evaluation
      │
      ▼
Best Model Selection
      │
      ▼
Save Model (.pkl)
      │
      ▼
Build Streamlit App
      │
      ▼
GitHub
      │
      ▼
Streamlit Deployment
```

---

# 🤖 Machine Learning Models Compared

The following classification algorithms were trained and evaluated:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)
- Gaussian Naive Bayes
- XGBoost

The best-performing model was selected based on evaluation metrics.

---

# 📊 Evaluation Metrics

The models were compared using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score

---

# 📁 Project Structure

```
Heart-Disease-Prediction/
│
├── app.py
├── notebook.ipynb
├── heart_disease_data.csv
│
├── heart_model.pkl
├── scaler.pkl
│
├── requirements.txt
├── README.md
├── .gitignore
├── LICENSE
│
├── assets/
│
└── screenshots/
      ├── home.png
      ├── prediction.png
      └── result.png
```

---

# 🚀 Installation

Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Heart-Disease-Prediction.git
```

Move into the project folder

```bash
cd Heart-Disease-Prediction
```

Install required libraries

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run app.py
```

---

# 💻 Streamlit Interface

The application provides an interactive interface where users can:

- Enter patient information
- Predict heart disease
- View prediction results
- View prediction probability
- Experience a clean and responsive UI

---

# 📷 Application Screenshots

## Home Page

![Home](screenshots/home.png)

---

## Prediction

![Prediction](screenshots/prediction.png)

---

## Result

![Result](screenshots/result.png)

---

# 📦 Model Files

The deployed application uses:

- heart_model.pkl
- scaler.pkl

These files were generated after training and are loaded during prediction.

---

# 📚 Learning Outcomes

Through this project, I gained practical experience in:

- Data Cleaning
- Exploratory Data Analysis
- Feature Engineering
- Data Preprocessing
- Machine Learning Model Training
- Model Evaluation
- Pickle Serialization
- Streamlit Application Development
- Git & GitHub
- Cloud Deployment

---

# 🔮 Future Improvements

Potential enhancements include:

- Hyperparameter Tuning
- Cross Validation
- Feature Selection
- SHAP Explainability
- Docker Containerization
- CI/CD Pipeline
- Cloud Deployment (AWS, Azure, GCP)
- Database Integration
- User Authentication
- Prediction History

---

# 👨‍💻 Author

**Nazmul Hosen**

Bachelor of Science in Information and Communication Engineering

Daffodil International University

GitHub: https://github.com/YOUR_USERNAME

LinkedIn: https://linkedin.com/in/YOUR_PROFILE

---

# ⭐ Support

If you found this project helpful, consider giving it a ⭐ on GitHub.

It motivates me to build more Machine Learning and AI projects.

---

# 📄 License

This project is licensed under the MIT License.

See the LICENSE file for more information.
