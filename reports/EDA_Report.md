# EDA Report: Customer Churn

Tools: Pandas (tables), Matplotlib and Seaborn (charts). All figures are in `reports/figures/`.

## 1. The data

| | Training file | Testing file |
|---|---|---|
| Rows (raw) | 440,833 | 64,374 |
| Rows after cleaning | 440,832 | 64,374 |
| Columns | 12 | 12 |
| Churn rate | **56.7%** | **47.4%** |

Columns: CustomerID (dropped), Age, Gender, Tenure (months), Usage Frequency, Support Calls, Payment Delay (days), Subscription Type (Basic/Standard/Premium), Contract Length (Monthly/Quarterly/Annual), Total Spend, Last Interaction (days since), **Churn** (target: 1 = left).

## 2. Cleaning

- 1 completely empty row in the training file: dropped.
- 0 duplicate rows, 0 other missing values, 0 impossible values (ages 18-65, tenure 1-60, spend 100-1000).
- Column names converted to snake_case; text categories trimmed and capitalised; numbers stored as floats converted to numeric; CustomerID dropped (it identifies a person, it does not explain churn).
- The pipeline still contains imputers (median for numbers, most-frequent for categories), so the deployed model also handles missing values in new data.

## 3. Class imbalance

Training split: 199,999 churners vs 152,666 stayers, a ratio of 1.31 to 1 (56.7% vs 43.3%). That is **mild, not real imbalance** (a real problem starts around 10 to 1). We still tested `class_weight="balanced"`: it did not improve any model (see Model Comparison Report), which confirms there is nothing to fix. We evaluate with precision, recall and F1, not accuracy only.
Figure: `eda_01_target_balance.png`.

## 4. What drives churn

Correlation with churn (Pearson), `eda_05_correlation.png`:

| Feature | Correlation | Meaning |
|---|---|---|
| support_calls | +0.57 | more calls to support, more churn |
| payment_delay | +0.31 | later payments, more churn |
| age | +0.22 | older customers churn more |
| last_interaction | +0.15 | longer since last contact, more churn |
| total_spend | -0.43 | higher spend, less churn |
| tenure | -0.05 | almost no effect |
| usage_frequency | -0.05 | almost no effect |

Categories (`eda_03_churn_rate_by_category.png`):

- **Contract length:** Monthly = **100%** churn; Quarterly 46.0%; Annual 46.1%.
- **Gender:** Female 66.7% vs Male 49.1%.
- **Subscription type:** nearly equal (Premium 55.9%, Standard 56.1%, Basic 58.2%): not a useful signal.

## 5. Hard thresholds in the training file

Customers who **stayed** never exceed these limits (`eda_02`, `eda_04`):

| Feature | Maximum / minimum among stayers |
|---|---|
| Age | at most 50 |
| Support calls | at most 5 |
| Payment delay | at most 20 days |
| Total spend | at least 500 |
| Contract | never Monthly |

Everyone above the limit churns (for example support calls > 6: 100% churn, payment delay > 20: 100%, age > 50: 100%). Real customer behaviour is never this clean, so the dataset is **synthetic and rule-generated**. This is why tree-based models can reach almost perfect scores.

## 6. Training file vs testing file

`eda_07_train_vs_test_drift.png`. Kolmogorov-Smirnov distance (0 = same distribution): support_calls 0.29, payment_delay 0.24, total_spend 0.20, age 0.15, others below 0.07. Means differ: support calls 3.6 vs 5.4, payment delay 13.0 vs 17.1, total spend 632 vs 541.

More important, the **relationships** differ. In the testing file stayers and churners share the same value ranges, Monthly contracts churn only 51.6% (vs 100%), and the churn rate is 47.4% (vs 56.7%). A model that learned the training rules cannot apply them to the testing file. See the Model Comparison Report, section 7.

## 7. Summary for the retention team

1. Watch customers with 4 or more support calls, payment delays over 15 days, and Monthly contracts.
2. High spenders and Quarterly/Annual contracts are the safest segment.
3. Subscription tier and tenure tell us almost nothing about churn here.
