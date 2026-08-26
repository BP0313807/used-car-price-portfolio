---
layout: default
---

# Predicting used-car value to identify potential bargains

> A reproducible machine-learning project that estimates the represented market value of used-car advertisements and flags asking prices at least 20% below the estimate for further human review.

**Tools:** Python · pandas · scikit-learn · Matplotlib · Seaborn  
**Market:** Pakistan  
**Currency:** Pakistani rupees (PKR)  
**Dataset:** [Used Car Price Prediction Dataset](https://www.kaggle.com/datasets/ahmedfakhar123/used-car-price-prediction-dataset)

---

## Executive summary

Used-car buyers can observe an asking price but do not directly observe the vehicle's fair market value. This project investigates whether characteristics available in an advertisement—such as model family, vehicle age, mileage, fuel type, engine capacity and transmission—can provide a consistent valuation benchmark.

A histogram gradient-boosting regression model was trained on 51,093 cleaned records and assessed on 12,774 held-out records. It achieved a mean absolute error (MAE) of **PKR 398,925**, compared with **PKR 2.79 million** for a median-price baseline. This represents an **85.7% improvement in MAE**. The model produced estimates within 20% of the advertised price for **88.4%** of the test records and achieved an R² of **0.935**.

The project demonstrates a useful screening process: listings priced at least 20% below the estimated value are flagged for manual investigation. It does **not** establish that a vehicle is mechanically sound, that its advertised price is genuine, or that it can be resold at the predicted amount. The predicted outcome should therefore be described as estimated listing value, not guaranteed resale value or profit.

| Held-out metric | Result |
|---|---:|
| Model MAE | PKR 398,925 |
| Baseline MAE | PKR 2,787,707 |
| MAE improvement | 85.7% |
| Median absolute percentage error | 6.1% |
| Predictions within 20% | 88.4% |
| R² | 0.935 |

## Data source and infrastructure

The source contains **78,630 Pakistani used-car listings**. It was downloaded as a CSV from Kaggle and processed locally in Python. Raw data is kept separate from generated outputs so that the original evidence is not overwritten. The repository contains the full analysis script, summary outputs and visualisations, while the source CSV is linked rather than republished.

This lightweight structure was selected because it is proportionate to a portfolio project and can be reproduced without proprietary infrastructure:

```text
data/Pakistan_Used_Cars.csv
        ↓
analysis.py
        ↓
cleaning → feature engineering → train/test split → model → evaluation
        ↓
outputs/*.json and *.csv + assets/img/*.png
```

Python and pandas support transparent data manipulation, while a scikit-learn pipeline keeps preprocessing and modelling steps together. Fixed random seeds make the train/test split and model repeatable. GitHub provides version control and GitHub Pages presents the findings to stakeholders.

## Data engineering

The preparation process was designed to create a defensible analytical population:

1. The index-like `Unnamed: 0` field was removed.
2. **1,621 records with missing prices** were excluded because the supervised target was unavailable.
3. **13,046 exact duplicate rows** were removed to prevent duplicated advertisements influencing training and evaluation.
4. **96 invalid records** were removed using transparent validity rules for year, mileage, price and engine capacity.
5. Manufacturer and model-family features were extracted from the listing title.
6. Vehicle age was calculated as 2026 minus model year.
7. Mileage was transformed using `log1p` to reduce the influence of extreme values.
8. Rare model families were grouped to control categorical cardinality.
9. A missingness indicator was added for auction rating because **96.0%** of that field was absent.

The resulting analytical population contained **63,867 records**, with 51,093 assigned to training and 12,774 to testing. Price deciles were used to stratify the random split so that both subsets retained a broadly comparable price distribution.

![Cleaned listing volume by manufacturer](assets/img/brand_listing_volume.png)

*Figure 1. Cleaned listing volume for the twelve most represented manufacturers.*

## Data analytics and modelling

The target price was transformed with `log1p` before modelling. This was appropriate because used-car prices were strongly right-skewed and errors at the high-price end would otherwise dominate the fitting process. Predictions were converted back to PKR using `expm1`.

Histogram gradient boosting was selected because it can represent non-linear relationships and interactions between features. The model used absolute-error loss, a learning rate of 0.08, 350 boosting iterations, 31 maximum leaf nodes and regularisation. Missing numeric values were median-imputed, while categorical variables were most-frequent-imputed and ordinal-encoded with an explicit value for unseen categories.

A simple median-price model provided the baseline. The trained model's MAE was approximately PKR 399,000, compared with PKR 2.79 million for the baseline. RMSE remained substantially higher than MAE at PKR 1.62 million, indicating that a minority of expensive or unusual vehicles produced large errors. This matters operationally: a strong overall R² does not make every individual valuation reliable.

![Observed asking prices versus predictions](assets/img/actual_vs_predicted.png)

*Figure 2. Held-out advertised prices compared with model estimates. Both axes use a logarithmic scale.*

Permutation importance was calculated on 5,000 held-out records. Model family and vehicle age contributed the greatest predictive information, followed by transmission and engine capacity. This aligns with the commercial expectation that depreciation and product identity are central to used-car valuation, while also demonstrating that the model is not relying on one variable alone.

![Permutation feature importance](assets/img/feature_importance.png)

*Figure 3. Change in log-price MAE after shuffling each feature in the held-out sample.*

## Deal-screening output

A listing was marked as a candidate when the discount to estimate—predicted value minus asking price, divided by predicted value—was at least 20%. This deliberately exceeds the test set's 6.1% median percentage error and creates a buffer before a record is reviewed. The rule identified **588** candidates in the held-out data.

| Illustrative vehicle | Asking price | Estimated value | Discount |
|---|---:|---:|---:|
| Suzuki Wagon R 2016 VXL | PKR 1,750,000 | PKR 2,245,063 | 22.1% |
| Toyota Corolla 2013 XLi VVTi | PKR 2,250,000 | PKR 2,978,821 | 24.5% |
| Honda Civic 2018 1.8 i-VTEC CVT | PKR 4,150,000 | PKR 5,260,284 | 21.1% |
| Suzuki Cultus 2006 VXR | PKR 700,000 | PKR 937,067 | 25.3% |
| Toyota Hilux 2012 Vigo Champ GX | PKR 4,600,000 | PKR 6,386,804 | 28.0% |

These examples are historical dataset records and are included to explain the decision rule. They are not current purchase recommendations.

## Recommendation

The model should be used as the first stage of a controlled purchasing process:

1. Rank current listings by the discount to predicted value.
2. Remove candidates without sufficient documentation.
3. Compare each candidate with live advertisements for the same model, year and specification.
4. Conduct identity, title, accident-history and mechanical checks.
5. Estimate repair, transport, advertising, finance and selling costs.
6. Purchase only when a conservative resale scenario retains an acceptable margin.

This workflow focuses human time on the most promising advertisements while preserving expert judgement at the point where omitted information matters most.

## Ethics, bias and limitations

- **Target limitation:** advertised price is not the achieved transaction price or future resale value.
- **Geographical limitation:** the data represents Pakistan and PKR; the model must not be applied directly to the UK market.
- **Omitted variables:** condition, accident history, service history, title status, seller type and location are not adequately represented.
- **Representation bias:** Toyota, Suzuki and Honda dominate the data, so performance for rare brands may be less reliable.
- **Temporal limitation:** no dependable listing date was available. The random holdout evaluates unseen records, not future market drift.
- **Automation risk:** an apparently undervalued listing could reflect damage, fraud or incorrect data. Human inspection is mandatory.
- **Privacy:** the analysis uses listing-level data but does not require personal identifiers. Future collection should minimise personal data and define retention and access controls.

## Future iterations

The strongest improvement would be to obtain dated records containing achieved sale prices. This would support chronological validation and directly align the model with realised value. Vehicle condition, service history, accident status, specification and regional information should also be added. Prediction intervals could communicate uncertainty more honestly than a single estimate. Finally, performance should be monitored by manufacturer and price band, and the model should be retrained when error or market conditions change materially.

## Reproducing the analysis

```bash
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
python analysis.py
```

Download `Pakistan_Used_Cars.csv` from the linked Kaggle dataset and place it in the `data` directory first.

## References

Fakhar, A. (2026) *Used Car Price Prediction Dataset*. Kaggle. Available at: <https://www.kaggle.com/datasets/ahmedfakhar123/used-car-price-prediction-dataset> (Accessed: 26 August 2026).

Friedman, J.H. (2001) ‘Greedy function approximation: A gradient boosting machine’, *The Annals of Statistics*, 29(5), pp. 1189–1232. doi: [10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451).

Pedregosa, F. *et al.* (2011) ‘Scikit-learn: Machine learning in Python’, *Journal of Machine Learning Research*, 12, pp. 2825–2830. Available at: <https://jmlr.org/papers/v12/pedregosa11a.html> (Accessed: 26 August 2026).

Scikit-learn developers (2026) *HistGradientBoostingRegressor*. Available at: <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html> (Accessed: 26 August 2026).

---

*This portfolio presents the public-data component of the Data Science Professional Practice assessment. Identity is intentionally omitted for anonymous marking.*
