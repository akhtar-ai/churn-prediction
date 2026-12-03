%%writefile README.md
# Telecom Customer Churn Prediction

**Live app:** TODO-paste-your-streamlit-link
**Tools:** Python, pandas, scikit-learn, SHAP, Streamlit

## Business problem
A telecom company loses customers every month. Keeping a customer is much cheaper than finding a new one. This project predicts which customers are likely to leave, so the retention team can contact them first.

## Data
IBM Telco Customer Churn dataset: 7,043 customers, 21 columns. About 26.5% of customers churned (imbalanced data).

## What I did
1. **Cleaning:** fixed `TotalCharges` (11 blank values were new customers with tenure 0, filled with 0), removed `customerID`.
2. **EDA:** found the main churn patterns (see insights below).
3. **Feature engineering:** merged "No internet/phone service" into "No", encoded Yes/No, one-hot encoded 3 columns.
4. **Modeling:** compared Logistic Regression, Decision Tree, Random Forest and XGBoost using a stratified 80/20 split and 5-fold cross-validation.
5. **Business tuning:** chose the decision threshold by minimising total cost, using training data only.
6. **App:** Streamlit app where a client uploads a CSV and gets churn probabilities.

## Key insights
- Month-to-month customers churn at 42.7%, versus 2.8% for two-year contracts.
- New customers leave the most (churn is highest in the first months).
- Fiber optic customers churn at 41.9%, more than double DSL (19.0%).
- Electronic check payers churn the most.
- Customers without tech support churn about 3 times more than those with it.
- TODO: add your top 3 features from the Random Forest importance and SHAP plot.

## Model results (test set)
| Model | Recall | Precision | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.564 | 0.659 | 0.608 | 0.842 |
| Logistic Regression (balanced) | 0.781 | 0.505 | 0.613 | 0.841 |
| Decision Tree | 0.807 | 0.500 | 0.618 | 0.831 |
| **Random Forest (final)** | 0.775 | 0.540 | 0.637 | 0.846 |
| XGBoost | 0.797 | 0.509 | 0.621 | 0.842 |

5-fold cross-validation ROC-AUC: Logistic Regression 0.846, Random Forest 0.847, XGBoost 0.846 (std 0.012). The differences are within noise, so on this dataset the data limits the score, not the algorithm. I chose Random Forest for its slightly better F1 and ROC-AUC.

## Business result
Using **assumed** costs (500 per lost customer, 50 per false alarm), the best threshold was 0.20. On the test set this catches 96% of churners (358 of 374) and cuts the expected cost from 54,350 to 36,850 (32% lower) compared with the default 0.5 threshold. Trade-off: about 62% of alerts are false alarms. The costs must be replaced with the client's real numbers.

## Run locally
    pip install -r requirements.txt
    streamlit run app/app.py

## Project structure
    app/       Streamlit app and sample data
    src/       preprocessing code shared by training and app
    models/    trained model, column list, threshold config
    reports/   charts and result tables
    notebooks/ analysis notebook

## Limitations
- Costs are assumptions. The data is a single public dataset.
- The model uses past patterns and does not prove cause and effect.
- ## prove
- <img width="1208" height="393" alt="image" src="https://github.com/user-attachments/assets/5d8680fd-e840-48c4-994e-b6ae2e382a9b" />

