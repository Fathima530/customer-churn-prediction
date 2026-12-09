# Step 1: Explore the Telco Customer Churn data
# Install once:  pip install pandas matplotlib
# Keep the Kaggle CSV file in the same folder as this script.

import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Basic look at the data
print(df.shape)
print(df.head())
df.info()

# TotalCharges is read as text because some values are blank
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print(df.isnull().sum())

# How many customers left?
print(df["Churn"].value_counts(normalize=True))

# Churn rate by group
df["ChurnFlag"] = (df["Churn"] == "Yes").astype(int)

for col in ["Contract", "InternetService", "PaymentMethod"]:
    df.groupby(col)["ChurnFlag"].mean().plot(kind="bar", title=f"Churn rate by {col}")
    plt.ylabel("Churn rate")
    plt.tight_layout()
    plt.show()

# Do newer customers or higher bills mean more churn?
for col in ["tenure", "MonthlyCharges"]:
    df.boxplot(column=col, by="Churn")
    plt.show()
