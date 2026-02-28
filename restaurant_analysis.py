# =====================================================
# DATA ANALYTICS USING PYTHON – SEMESTER PROJECT
# Dataset: Restaurant Dataset
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import accuracy_score, confusion_matrix

# -----------------------------------------------------
# Task 1: Data Understanding
# -----------------------------------------------------

df = pd.read_csv("Dataset .csv")

print("\nFirst 5 Rows:\n", df.head())
print("\nLast 5 Rows:\n", df.tail())
print("\nShape:", df.shape)
print("\nColumns:\n", df.columns.tolist())
print("\nInfo:")
print(df.info())

# -----------------------------------------------------
# Task 2: Exploratory Data Analysis (EDA)
# -----------------------------------------------------

# Univariate Analysis
plt.figure()
sns.histplot(df['Aggregate rating'], bins=10)
plt.title("Aggregate Rating Distribution")
plt.show()

plt.figure()
sns.boxplot(y=df['Average Cost for two'])
plt.title("Average Cost for Two Boxplot")
plt.show()

# Bivariate Analysis
plt.figure()
sns.scatterplot(x='Average Cost for two', y='Aggregate rating', data=df)
plt.title("Cost vs Rating")
plt.show()

plt.figure()
sns.scatterplot(x='Votes', y='Aggregate rating', data=df)
plt.title("Votes vs Rating")
plt.show()

# Multivariate Analysis
plt.figure()
sns.boxplot(x='Price range', y='Aggregate rating', data=df)
plt.title("Price Range vs Rating")
plt.show()

# -----------------------------------------------------
# Task 3: Missing Values & Outliers
# -----------------------------------------------------

print("\nMissing Values:\n", df.isnull().sum())

plt.figure()
sns.boxplot(y=df['Votes'])
plt.title("Votes Outliers")
plt.show()

# -----------------------------------------------------
# Task 4: Spread of Data
# -----------------------------------------------------

print("\nRating Statistics:")
print("Mean:", df['Aggregate rating'].mean())
print("Median:", df['Aggregate rating'].median())
print("Std Dev:", df['Aggregate rating'].std())
print("Skewness:", df['Aggregate rating'].skew())
print("Kurtosis:", df['Aggregate rating'].kurt())

# -----------------------------------------------------
# Task 5: Automating EDA
# -----------------------------------------------------

def automated_eda(data):
    print("\nDescribe:\n", data.describe())
    print("\nNull values:\n", data.isnull().sum())
    print("\nCorrelation:\n", data.corr(numeric_only=True))

automated_eda(df)

# -----------------------------------------------------
# Task 6: Regression Analysis
# -----------------------------------------------------

X = df[['Average Cost for two', 'Votes']]
y = df['Aggregate rating']

print("\nCovariance Matrix:\n", np.cov(X.T, y))
print("\nCorrelation:\n", df[['Average Cost for two', 'Votes', 'Aggregate rating']].corr())

# -----------------------------------------------------
# Task 7: Supervised Learning – Regression
# -----------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

reg_model = LinearRegression()
reg_model.fit(X_train, y_train)

y_pred = reg_model.predict(X_test)

# -----------------------------------------------------
# Task 9: Overfitting & Underfitting
# -----------------------------------------------------

print("\nTraining Score:", reg_model.score(X_train, y_train))
print("Testing Score:", reg_model.score(X_test, y_test))

# -----------------------------------------------------
# Task 10: Classification Task
# -----------------------------------------------------

df['High_Rating'] = (df['Aggregate rating'] >= 4.0).astype(int)

X_cls = df[['Average Cost for two', 'Votes']]
y_cls = df['High_Rating']

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_cls, y_cls, test_size=0.2, random_state=42
)

cls_model = LogisticRegression(max_iter=1000)
cls_model.fit(X_train_c, y_train_c)

y_cls_pred = cls_model.predict(X_test_c)

print("\nClassification Accuracy:", accuracy_score(y_test_c, y_cls_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test_c, y_cls_pred))

# -----------------------------------------------------
# Task 11 & 12: Model Evaluation
# -----------------------------------------------------

print("\nRegression Metrics:")
print("MSE:", mean_squared_error(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# -----------------------------------------------------
# Task 13: Data Visualization Summary
# -----------------------------------------------------

plt.figure()
sns.regplot(x='Votes', y='Aggregate rating', data=df)
plt.title("Votes vs Rating Regression Line")
plt.show()

print("\nRESTAURANT DATA ANALYSIS PROJECT COMPLETED")
