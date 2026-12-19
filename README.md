# Predicting Medical Insurance Cost Using Machine Learning and Explainable AI

This project predicts medical insurance premiums with three tree-based ensemble models: Random Forest (RF), Gradient Boosting Machine (GBM) and Extreme Gradient Boosting (XGBoost). It then explains the predictions with Explainable AI (XAI) methods: SHAP and Individual Conditional Expectation (ICE) plots.

This notebook is an independent reproduction of the study by Orji and Ukwandu (2024); see [Reference](#reference).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Niloufar-Fathollahi/medical-insurance-cost-ml-xai/blob/main/predicting_medical_insurance_cost_using_ml_and_xai.ipynb)

## Dataset

- **Source:** [Medical Insurance Premium Prediction (Kaggle)](https://www.kaggle.com/datasets/tejashvi14/medical-insurance-premium-prediction), licensed CC0-1.0
- **Size:** 986 policyholder records, 10 input features and 1 target
- **Features:** Age, Diabetes, BloodPressureProblems, AnyTransplants, AnyChronicDiseases, Height, Weight, KnownAllergies, HistoryOfCancerInFamily, NumberOfMajorSurgeries
- **Target:** `PremiumPrice`

## Methodology

1. **Data preparation:** duplicate and missing-value checks, descriptive statistics, and exploratory data analysis.
2. **Feature engineering:** Body Mass Index (BMI) and a BMI category (one-hot encoded); correlation analysis.
3. **Modelling:** the final features are standardised, ranked by mutual information and split into 75% training and 25% test data.
4. **Model training:** RF, GBM and XGBoost, each tuned with `GridSearchCV`.
5. **Evaluation:** R², MAE, RMSE and MAPE, together with training time and memory use; learning curves, residual and Q-Q plots, and prediction-error plots.
6. **Explainability:** SHAP (beeswarm and importance plots) and centred ICE plots with a PDP average line.

## Results (test set)

| Model   | Test R² (%) | MAE      | RMSE     | MAPE (%) |
|---------|-------------|----------|----------|----------|
| XGBoost | 85.08       | 1,612.81 | 2,343.10 | 6.79     |
| GBM     | 84.86       | 1,730.65 | 2,360.64 | 7.23     |
| RF      | 84.32       | 1,374.53 | 2,402.59 | 5.79     |

- All three models perform similarly (test R² ≈ 84–85%, MAPE < 10%).
- XGBoost has the highest test R² but is by far the most computationally expensive model.
- Random Forest has the lowest MAE and MAPE.
- SHAP and ICE agree that **Age** and **BMI** are the most influential features, followed by **AnyTransplants** and **AnyChronicDiseases**.

## How to run

The notebook is designed for **Google Colab**.

1. Click the **Open in Colab** badge above.
2. To download the dataset automatically, add a Kaggle API token in Colab: click the 🔑 **Secrets** icon in the left sidebar, add a secret named `KAGGLE_API_TOKEN` and enable notebook access. Alternatively, download `Medicalpremium.csv` from Kaggle and upload it to the Colab session.
3. Run the cells in order. Preprocessed data and trained models are cached in Google Drive, so later runs are much faster.

To run locally instead, install the dependencies:

```bash
pip install -r requirements.txt
```

## Repository structure

```
├── predicting_medical_insurance_cost_using_ml_and_xai.ipynb   # full analysis
├── requirements.txt                                           # Python dependencies
└── README.md
```

## Reference

Orji, U., & Ukwandu, E. (2024). Machine learning for an explainable cost prediction of medical insurance. *Machine Learning with Applications, 15*, 100516. https://doi.org/10.1016/j.mlwa.2023.100516

## Author

**Niloufar Fathollahi** · [LinkedIn](https://www.linkedin.com/in/niloufarfathollahi/)
