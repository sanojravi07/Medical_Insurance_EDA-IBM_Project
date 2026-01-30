import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import cross_val_score, train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
import scipy.stats as stats
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("data/medical_insurance_dataset.csv", header = None)
print()
print("Dataset head before adding headers :")
print()
print(df.head())
print()

headers = ["age", "gender", "bmi", "no_of_children", "smoker", "region", "charges"]
df.columns = headers

print("Dataset head after adding header names :")
print()
print(df.head())
print()

df.replace('?', np.nan, inplace = True) #replacing "?" with NaN values.
df.replace(r'^\s*$', np.nan, regex=True, inplace=True)

df["age"] = pd.to_numeric(df["age"], errors="coerce")
df["smoker"] = pd.to_numeric(df["smoker"], errors="coerce")

max_smoker_status = df["smoker"].value_counts().idxmax()
df["smoker"] = df["smoker"].fillna(max_smoker_status)

mean_age = df["age"].mean()
df["age"] = df["age"].fillna(mean_age)

df["age"] = df["age"].astype(int)
df["smoker"] = df["smoker"].astype(int)

df[["charges"]] = df[["charges"]].round(2)
print("Dataset info after all convertions and cleaning :")
print()
print(df.info())
print()
print()

print("***Exploratory Data Analysis***")
print()

print("Regression Plot :")

plt.figure(figsize=(6, 5))
sns.regplot(x = "bmi", y = "charges", data = df, line_kws = {"color" : "red"})
plt.title("Regression Plot between BMI and Charges")
plt.xlabel("BMI")
plt.ylabel("Charges")
plt.ylim(0,)
print()

print("Box Plot :")
plt.figure(figsize = (6, 5))
sns.boxplot(x = "smoker", y = "charges", data = df)
plt.title("Box Plot between Smoker and Charges")
print()



print("Correlation Matrix :")
corr_mat = df.corr()
print(corr_mat)
print()
print()

print("***Model Developing and Refinement***")
print()

print("R^2 score of SLR :")

X = df[["smoker"]]
Y = df["charges"]
lr1 = LinearRegression()
lr1.fit(X, Y)
R2sq_lr1 = lr1.score(X, Y)
print(f"R^2 score of SLR model : {R2sq_lr1}" )
print()

print("R^2 score of MLR :")

Z = df[["age", "gender", "bmi", "no_of_children", "smoker", "region"]]
lr1.fit(Z, Y)
print("R^2 score of MLR model :", lr1.score(Z, Y))
print()

print("R^2 score of Training Pipeline :")

Input = [("scale", StandardScaler()), ("polynomial", PolynomialFeatures(include_bias = False)), ("model", LinearRegression())]
pipe = Pipeline(Input)
Z = Z.astype(float)
pipe.fit(Z, Y)
ypipe = pipe.predict(Z)
R2_score_pipe = r2_score(Y, ypipe)
print("R^2 score of Pipeline model:", R2_score_pipe)
print()

print("R^2 score of Ridge regression :")

x_data = Z
y_data = Y
x_train, x_test, y_train, y_test = train_test_split(x_data, y_data, test_size = 0.20, random_state = 1)

RidgeModel = Ridge(alpha = 0.1)
RidgeModel.fit(x_train, y_train)
yhat_ridge = RidgeModel.predict(x_test)
r2_score_ridge = r2_score(y_test, yhat_ridge)
print("R^2 score of Ridge Regression model :", r2_score_ridge)
print()

print("R^2 score of Polynomial Regression :")

pr = PolynomialFeatures(degree = 2)
x_train_pr = pr.fit_transform(x_train)
x_test_pr = pr.fit_transform(x_test)
RidgeModel.fit(x_train_pr, y_train)
yhat_pr = RidgeModel.predict(x_test_pr)
r2_score_pr = r2_score(y_test, yhat_pr)
print("R^2 score of polynomial regression :", r2_score_pr)
print()


plt.show()
plt.close()