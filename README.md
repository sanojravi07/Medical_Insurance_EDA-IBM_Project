# Medical Insurance Cost Prediction

This is a mini machine learning project that predicts medical insurance charges based on customer demographic and health information.

---

## Project Overview

The goal of this project is to analyze a medical insurance dataset and build regression models to predict insurance charges.

The workflow includes:

- Data cleaning and preprocessing  
- Exploratory Data Analysis (EDA)  
- Feature correlation analysis  
- Model building and comparison  

---

## Dataset Features

- Age  
- Gender  
- BMI  
- Number of Children  
- Smoker  
- Region  
- Charges (Target Variable)

---

## Technologies Used

- Python  
- Pandas  
- NumPy  
- Matplotlib  
- Seaborn  
- Scikit-learn  

---

## Models Implemented

- Simple Linear Regression  
- Multiple Linear Regression  
- Polynomial Regression  
- Ridge Regression  
- Pipeline Model (Scaling + Polynomial + Linear Regression)

---

## Results (R² Score)

| Model | R² |
|------|----|
| Simple Linear Regression | 0.62 |
| Multiple Linear Regression | 0.75 |
| Polynomial Regression | 0.78 |
| Ridge Regression | 0.67 |
| Pipeline Model | 0.84 |

Best performing model: **Pipeline Regression**

---

## Key Insights

- Smoking status has the strongest correlation with insurance charges.
- BMI and age also significantly impact cost.
- The pipeline model provides the highest prediction accuracy.

---
