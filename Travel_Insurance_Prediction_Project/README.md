
# Travel Insurance Purchase Prediction

## Project Overview
This project predicts whether a customer is likely to purchase travel insurance using machine learning classification models.

## Dataset
Synthetic dataset generated for academic demonstration with the following features:
- Age
- AnnualIncome
- FamilyMembers
- ChronicDiseases
- FrequentFlyer
- EverTravelledAbroad
- Target: TravelInsurance

## Models Used
- Logistic Regression (baseline, interpretable)
- Random Forest Classifier (captures non-linear relationships)

## Steps
1. Data loading and EDA
2. Feature scaling
3. Model training and evaluation
4. Feature importance analysis
5. Sample prediction

## Performance Metrics
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

## How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python main.py
```

## Key Insights
- Annual income, frequent flying, and international travel history strongly influence insurance purchase.
- Random Forest outperforms Logistic Regression due to non-linear patterns.
