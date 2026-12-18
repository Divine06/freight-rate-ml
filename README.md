# Freight Rate Prediction

Predicts `posted_rate` for freight loads. Final model: robust log-linear regression + gradient-boosted residual correction.

## Run

```bash
python -m pip install -r requirements.txt
python src/validate.py      # time-based validation -> outputs/validation_*.csv
python src/predict.py       # fits final model, writes validation_predictions.csv + outputs/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv \
                --december-predictions outputs/december_chart_inputs.csv \
                --output-dir outputs/scorer_results
```

Data lives in `data/` (copied from the assessment archive; hyphens renamed to underscores).

## Layout
- `src/features.py` - cleaning and feature engineering (no label use)
- `src/model.py` - `HybridModel` (final) and `LogRateModel` (pure GBM, comparison)
- `src/validate.py` - forward-chaining validation (train on past months, predict the next), label-noise audit
- `src/predict.py` - final fit and submission files

## Key decisions
- **Split:** the real test (Nov-Dec 2025) is in the future, so validation is forward-chaining: Aug, Sep and Oct 2025 are each predicted from only earlier months.
- **Cleaning:** negative weights (sign flips) -> `abs()`; missing weight kept as NaN + indicator; missing `market_index` -> that day's mean.
- **market_index:** its raw level swings seasonally but rates do not follow it, and models using it did worse. Only its deviation from a 30-day centred trend is used.
- **Label noise:** ~1.4% of rates are 2-5x too high or ~0.2-0.4x too low, uniformly across months and equipment. The base model is Huber-robust, and the boosting stage ignores these rows.
- **Unseen cities:** 8 validation cities are absent from training, so geography enters through coordinates, not city names.
- **December chart:** `market_index` = that day's validation-set mean; `quote_signal` held constant at the validation Dry Van median, so only the date moves the line.
