# Customer Churn Prediction

Predicts which telecom customers are likely to leave, and why, so a business can contact them before they go.

**Live app:** [https://customer-churn-prediction-rfjkhzib3xzs78skakfszo.streamlit.app/]

## Problem
Keeping an existing customer costs less than finding a new one. This project predicts churn from customer details such as contract type, tenure and monthly charges.

## Data
[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) from Kaggle: 7,043 customers, 20 input columns. About 26.5% of customers churned, so the classes are imbalanced.

## What I found
- Month-to-month customers churn about 43%, against about 11% (one year) and about 3% (two year).
- Fiber optic customers churn about 42%, against about 19% for DSL.
- Electronic check users churn about 45%, against about 15-19% for other payment methods.
- Customers who left are mostly new (median tenure about 10 months, against about 38 for those who stayed) and pay higher monthly bills.

## Method
1. Explored the data and fixed 11 blank `TotalCharges` values. All were new customers with tenure 0, so they were set to 0.
2. One-hot encoded the text columns and split the data 80/20, keeping the churn rate equal in both sets.
3. Compared four models with 5-fold cross-validation on the training data only.
4. Handled imbalance with class weights.
5. Tuned the best models with GridSearchCV.
6. Chose the decision threshold (0.565) on training data to catch at least 75% of churners.
7. Tested once on unseen data.
8. Explained the model with SHAP.

## Model comparison (cross-validation, training data)
| Model | Recall | Precision | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.803 | 0.518 | 0.629 | 0.846 |
| Decision Tree | 0.793 | 0.488 | 0.603 | 0.826 |
| Random Forest | 0.645 | 0.565 | 0.603 | 0.824 |
| XGBoost | 0.809 | 0.520 | 0.633 | 0.847 |

After tuning, XGBoost reached ROC-AUC 0.849 and Logistic Regression 0.846. The difference is small, so I chose XGBoost for the final model, mainly because it works well with SHAP.

## Final result (1,409 unseen customers)
- **Recall 0.76:** caught 284 of 374 customers who left.
- **Precision 0.54:** 284 of 530 flagged customers really left.
- **ROC-AUC 0.846**, close to the cross-validation score, so the model is not overfitted.

I focused on recall because missing a customer who is about to leave costs more than an extra retention call.

## Key drivers (SHAP)
Tenure, contract type, fiber optic internet, electronic check payment and monthly charges matter most. Customers with tech support or online security are less likely to leave.

## Business recommendations
- Offer new month-to-month customers a discount to move to a one-year contract.
- Look into why fiber optic customers leave more (price or service quality).
- Encourage automatic payment methods instead of electronic check.

## Limitations
- The dataset is from one telecom company, so results may not apply elsewhere.
- Precision is 0.54, so about half of the flagged customers will not actually leave.
- The app estimates total charges as tenure x monthly charges.

## Run it yourself
```
pip install -r requirements.txt
streamlit run app.py
```

## Tools
Python, Pandas, Scikit-learn, XGBoost, SHAP, Streamlit.
