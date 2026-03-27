# 🏦 Bank Customer Analytics: Churn & Salary Predictor (Streamlit Web App)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app-url.streamlit.app/) 
*(Note: Replace the link above with your actual Streamlit deployment URL)*

## 📌 Project Overview
This repository contains an end-to-end Machine Learning web application built with **Streamlit** and **TensorFlow/Keras**. It serves as an interactive dashboard that utilizes Artificial Neural Networks (ANNs) to perform two distinct predictive tasks based on bank customer data:
1. **Customer Churn Prediction (Classification):** Identifies the probability of a customer leaving the bank.
2. **Estimated Salary Prediction (Regression):** Predicts a customer's estimated salary based on their demographic and financial profile.

This project demonstrates practical skills in deep learning architecture, data preprocessing, and model deployment in a cloud environment.

## ⚙️ Tech Stack & Tools
* **Frontend/Deployment:** Streamlit, Streamlit Community Cloud
* **Deep Learning Framework:** TensorFlow (CPU optimized for deployment), Keras
* **Data Manipulation & Preprocessing:** Pandas, NumPy, Scikit-Learn (StandardScaler, LabelEncoder, OneHotEncoder)
* **Language:** Python 3.x

## 🧠 The Models
Both models were trained on the `Churn_Modelling.csv` dataset, learning complex, non-linear patterns from 10,000 customer records.

### 1. The Churn Classifier
* **Architecture:** Multi-layer ANN with `ReLU` hidden layers and a `Sigmoid` output layer.
* **Loss Function:** `binary_crossentropy`
* **Use Case:** Allows bank representatives to input customer details (like Credit Score, Age, Tenure, and Balance) and instantly receive a churn risk probability, enabling proactive retention strategies.

### 2. The Salary Regressor
* **Architecture:** Multi-layer ANN with `ReLU` hidden layers and a `Linear` output layer.
* **Loss Function:** `mean_squared_error` (MSE)
* **Use Case:** Estimates income levels for targeted marketing campaigns or credit limit assessments.

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [[https://github.com/Hridesh14/your-repo-name.git](https://github.com/Hridesh14/your-repo-name.git](https://github.com/Hridesh14/ANN-Salary-Prediction-Regression/edit/main/README.md))
   cd ANN-Salary-Prediction-Regression
Create and activate a virtual environment:

Bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
Install dependencies:

Bash
pip install -r requirements.txt
Launch the Streamlit app:

Bash
streamlit run app.py
📁 Repository Structure
app.py: The main Streamlit application script containing the UI and prediction logic.

model.h5 / model.keras: The saved weights of the trained neural network.

scaler.pkl: The saved Scikit-Learn standard scaler used to transform user inputs before prediction.

requirements.txt: The list of dependencies required for Streamlit Cloud deployment (uses tensorflow-cpu to respect memory limits).

ann.ipynb: The Jupyter Notebook containing the original exploratory data analysis (EDA) and model training code.

👨‍💻 About the Developer
Developed by Hridesh Maithani Currently diving deep into Deep Learning and end-to-end model deployment.

GitHub Profile
