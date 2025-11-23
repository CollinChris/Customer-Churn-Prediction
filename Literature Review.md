# Customer Churn Prediction in Online Grocery Retail  
## Literature Review (2023–2025) – Tabular Classification Focus

### Project Context
**Problem Statement**: "How can we predict which customers are likely to stop making online grocery purchases in the next quarter?"

This review is to identify and document best practices, state-of-the-art models, feature engineering strategies, and evaluation metrics relevant to predicting customer churn highlighting challenges unique to the online grocery domain, such as seasonality, customer behavior patterns, and data imbalance.

---

## Key Findings Summary

| Area                        | Best-in-Class (2023–2025)                              | Grocery-Specific Recommendation                     |
|-----------------------------|--------------------------------------------------------|-----------------------------------------------------|
| **Top Performing Models**   | LightGBM, XGBoost, CatBoost → still champions<br>TabNet + Neural meta-models (2nd place)<br>Stacking/hybrids (SOTA on public retail datasets) | Start with **LightGBM** (fast, robust to imbalance)<br>Upgrade to **LightGBM + TabNet stacking** if AUC plateaus |
| **Highest Reported Metrics**| AUC 0.95–0.996<br>F1 0.95–0.98 (with SMOTE/ADASYN)<br>Top-decile lift 10–15× | Target **AUC ≥ 0.94** and **Precision@20% ≥ 0.60** for campaign ROI |
| **Must-Have Features**      | Classic RFM + extensions<br>Behavioral (app vs web, delivery type, time-of-day)<br>Price sensitivity (% on promo)<br>Basket composition (% fresh, category diversity)<br>Seasonality flags & spatial proxies | Add **delivery experience** (late deliveries, refund rate) – strongest grocery predictor after recency |

- To avoid unnecessary complexity and save computing power, we'll use gradient boosting methods since the metrics of models are all in similar ranges as seen below.

---

## State-of-the-Art Models (Tabular Classification)

| Model Family              | Examples                     | AUC Range (Retail/Grocery) | Notes |
|---------------------------|------------------------------|----------------------------|-------|
| Gradient Boosting         | XGBoost, LightGBM, CatBoost  | 0.94–0.99                  | Consistent winners; grocery baselines |
| Tree Ensembles            | Random Forest                | 0.91–0.96                  | Highly interpretable |
| Attention/Transformer     | TabNet, FT-Transformer       | 0.96–0.99                  | Strong when sequence matters |
| Hybrid/Meta               | Stacking (GBM + TabNet), ProfTree, MNeuralTab | 0.97–0.996                 | Current SOTA on Olist/REES46 datasets |
| Deep Sequential           | LSTM/GRU + RFM features      | 0.95–0.98                  | Helps with seasonality & order patterns |

**2025 Trend**: Pure ML still beats pure DL on tabular churn; best results come from **boosting + attention-based meta-learners**.

---

## Critical Feature Engineering Strategies

### 1. Core RFM+ (always include)
- Recency: days since last order, days since last login
- Frequency: orders per month, items per order
- Monetary: total spend, avg basket value, % spent on promotion

### 2. Grocery-Specific Behavioral Features (high predictive power)
- % of orders same-day vs scheduled
- % fresh produce / perishables
- Category diversity (entropy of departments)
- Average discount depth & promo dependency
- Delivery slot preference (morning vs evening)
- Late delivery ratio, refund rate, customer service contacts

### 3. Temporal & Seasonal
- Holiday spike flags, summer dip indicator
- Trajectory features (e.g., declining basket size trend)

### 4. Advanced
- Spatial features (distance to warehouse, zone-level churn rate)
- Neighborhood contagion effects (spatial probit models show +20% risk)

**Feature Selection Best Practice**: Recursive Feature Elimination (RFE) + SHAP values → routinely keeps ~30–50 features.(In this context of our synthetic data for this capstone project, there are only 10 features so reducing them with these methods would be unnecessary.)

---

## Evaluation Metrics (Imbalanced Data → Avoid Accuracy!)

| Metric              | Why It Matters in Grocery Churn                     | Target |
|---------------------|-----------------------------------------------------|--------|
| AUC-ROC             | Threshold-independent baseline                      | ≥ 0.94 |
| PR-AUC              | Better for severe imbalance (churn <10%)            | ≥ 0.65 |
| Recall@K / Precision@K | Directly drives campaign size & cost              | Precision@20% ≥ 0.60 |
| Top-decile Lift     | Business KPI                                        | 8–15× |
| F1-Score (macro)    | Balanced view                                       | ≥ 0.85 |
| Expected Maximum Profit (EMPC) / Profit curves | Aligns with retention budget                  | Recommended final metric |

- EMPC integrates cost of retention vs. cost of churn which we do not have in the synthetic dataset, so with the domain knowledge that retention costs are 5–25 times lower than acquisition, we'll use recall as the final metric to flag more customers to retain since in general the retention costs are lower.

---

## Domain-Specific Challenges in Online Grocery

| Challenge                    | Impact                                          | Mitigation Strategy |
|------------------------------|-------------------------------------------------|---------------------|
| Strong Seasonality           | Holiday spikes → concept drift                  | Seasonal dummy variables, rolling retraining |
| High Price Sensitivity       | Customers churn when promos disappear           | % promo spend feature, segment-specific models |
| Delivery Experience          | One late delivery → 60–75% churn probability    | Late delivery ratio as top feature |
| Class Imbalance (5–20% churn)| Majority classifier trivial                    | SMOTE/ADASYN + class weights + ensemble resampling |
| Neighborhood Contagion       | Churn spreads geographically                   | Spatial lag variables or cluster-based sampling |

---

## Notable Case Studies

| Study / Dataset                | Key Insight                                      | Result |
|--------------------------------|--------------------------------------------------|--------|
| Madrid Online Grocery (2023)   | Spatial autocorrelation of churn                 | +20% risk from nearby churners → AUC 0.92 |
| Olist + REES46 E-commerce      | MNeuralTab hybrid                                | AUC 0.996 with SMOTE + NCA |
| Brazilian Supermarket Delivery | Delivery delays strongest predictor after recency| 97% accuracy with RF |
| Food Delivery Platform (India) | Personalized offers reduced churn 30%            | ROI-positive campaigns |

---

## Recommendations for Our Project

1. **Baseline Model**: LightGBM with RFM + 20 grocery behavioral features + SMOTE
2. **Advanced Path**: LightGBM, XGBoost, Catboost tuning for highest recall metrics with accceptable tradeoff
3. **Evaluation**: Primary = Recall with consideration to precision tradeoff, Secondary = AUC/PR-AUC
4. **Next Sprint**: EDA with these patterns in consideration for our data

---

## References & Key Papers (2023–2025)

- Customer Churn Prediction: A Systematic Review (MDPI, 2025)
- MNeuralTab: State-of-the-Art Tabular Meta-Modeling (Springer, 2025)
- Spatial Models for Online Retail Churn (ScienceDirect, 2023)
- Profit-Driven Churn Prediction with Tabular Data (Preprints.org, 2025)
- Churn Prediction Using Ensemble and SMOTE (Multiple sources, 2024–2025)

---