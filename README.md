# Diamond Price Estimation | Model Comparison in Python

I built a Python regression comparison to estimate recorded diamond prices from size, dimensions, and quality grades. To make the comparison reproducible, I used a public dataset and compared three models on the same 16,172 held-out records.

**Main finding.** Gradient boosting reduced mean absolute error from **$728 to $295** compared with linear regression. The best model provides a benchmark for spotting unusual price differences.

[Verification script](analysis/verify.py) · [Public dataset](https://github.com/mwaskom/seaborn-data/blob/master/diamonds.csv) · [Original report](Diamond%20Analysis%20Report.docx)

## What I built

The original project tested several regressors, including linear regression, K-nearest neighbors, random forest, and support vector regression. The reproducible comparison uses pandas and scikit-learn to evaluate a median-price baseline, linear regression, and gradient boosting using carat, dimensions, cut, color, and clarity.

## What I found

### Price generally rose with carat

The spread at similar carat values shows why carat alone gives an incomplete price estimate.

![Carat versus recorded price](charts/carat-and-price.svg)

### Gradient boosting had the lowest holdout error

| Model | MAE (USD) | RMSE (USD) | Holdout R² |
| --- | ---: | ---: | ---: |
| Training-set median | $2,777.65 | $4,217.53 | −0.1383 |
| Linear regression | $728.29 | $1,111.23 | 0.9210 |
| Gradient boosting | **$294.65** | **$569.75** | **0.9792** |

![Price error for all three models](charts/model-errors.svg)

### Individual estimates still vary

The dashed line marks an exact estimate. The spread around it shows the remaining error even for the best model in this comparison.

![Gradient boosting estimates against recorded holdout prices](charts/estimated-vs-recorded.svg)

## How I verified it

- Used the public diamonds CSV for a new analysis. The original script references a local file that is absent from the repository, so the original model rankings remain unverified.
- Retained **53,920 of 53,940 records** after excluding zero dimensions and any incomplete model inputs. Grouped identical feature profiles on one side of a seeded split and evaluated all models on the same **16,172 held-out records**.
- Fit category encoding on training data only and reported errors in USD. The original script scaled the target, so its reported RMSE of 0.28 was in standardized units.
- Reviewed the [original script](Diamannd_7_11_backup_7_11.py) and [combined project report](ML%20ProjectReport.docx).

From the repository root, download the public CSV linked above, then run:

```bash
python -m pip install pandas==2.2.3 scikit-learn==1.8.0 matplotlib==3.10.8
python analysis/verify.py /path/to/diamonds.csv
```

The CSV used for the reported results has SHA-256 `9574730b03aba241d899c4a97511c5061b19358fab89510774fb6c24168345c4`.

## What action it supports

Use the model as a benchmark for comparable records and investigate large price differences. Pricing current inventory would require recent comparable prices and validation across price bands and quality grades.
