# Google Mumbai Data Challenge 2026: Air Quality Mapping & Forecasting

**1st place overall** in the [Google Mumbai Data Challenge 2026](https://zindi.africa), delivered by Beyond.Representation
with Google and Zindi. Winners announced at The Quorum, Mumbai, on 19 November 2026.

This repository holds the **winning solution**: the exact code, documentation and submission file that went through Zindi's
code review (submission `QmJVLW9R`, file `submission_v6_10Nov.csv`).

![Architecture](architecture.png)

## The task

Forecast hourly PM2.5 (µg/m³) at four Mumbai monitoring stations (Malad West, Shivaji Nagar, Borivali East, Byculla) for the
hours in Zindi's test file, using only the data available at the forecast time. The private leaderboard scored 11–12
November 2026: 192 hours, 16 to 63 hours after the last training hour, right after Diwali. Metric: RMSE.

## How we got here: many ideas, one winner

We built and tested many versions before choosing what to submit. Each version was checked the same way: a rolling backtest
that refits the model at earlier dates and scores the two days starting three days later, just like the competition.

Along the way we tried, among other things:
- calendar, last-year and "days from Diwali" features;
- fitted model weights instead of a plain average, and a residual model on top of the blend;
- weather forecasts (Open-Meteo) as extra inputs, and special handling of fireworks nights;
- a neural network and Google's TimesFM forecasting model, for comparison.

Many of these looked good on one window and worse on the next, so they didn't make it. For the final selection we chose two
submissions: **v6**, a simple and robust gradient-boosting forecaster that uses only Zindi's data, and v11.2, a later version
with weather features. **v6 scored better on the private leaderboard and won.**

## The winning approach (v6) in short

- **Direct multi-horizon forecasting:** one model learns "PM2.5 *h* hours after the forecast time" for every horizon at once,
  from 33 features computed only from data up to that time (recent levels, daily cycle, trends, the city-wide average).
- **Baseline plus learned deviation:** the models predict the difference from a strong baseline (half "same hour over the
  last 7 days", half "7-day mean"), which is far more stable than predicting raw values.
- **Four models, averaged:** LightGBM (raw and log target), XGBoost and CatBoost, each averaged over fixed seeds, plus a
  short-horizon specialist for the first 60 hours.
- **Small corrections chosen on backtests:** shrink long-horizon deviations towards the baseline, a mild seasonal factor, and
  a fix for the 23:00/00:00 hours that the data source had stopped reporting.
- **Competition data only:** no weather or other external data. CPU only, fixed seeds, pinned library versions.

Full details (data cleaning, features, models, validation, run time, results): **[SOLUTION.md](SOLUTION.md)** and
[Documentation_v6.pdf](Documentation_v6.pdf). These were written for Zindi's code review, when the private leaderboard
showed rank 3; the final results after code review placed this solution 1st.

## Results

| Metric | Value |
|---|---|
| Final result | **1st place overall** |
| Public leaderboard RMSE | 74.602 |
| Rolling backtest, 4 folds in 2026, RMSE | 15.63 (vs 16.79 for the baseline alone) |
| Dense backtest, 365 daily origins, RMSE May–Oct / Nov–Apr | 12.87 / 37.01 |

## Reproduce the submission

1. Python 3.13 and the pinned libraries:
   ```bash
   pip install -r requirements.txt
   ```
2. Download the competition files from Zindi and put them in `data/`: `Train.csv`, `Test.csv`, `SampleSubmission.csv`,
   `Stations.csv` and `AdditionalHistory.zip`. They are not included here (Zindi's rules).
3. Run (about 35 minutes on 4 CPU cores):
   ```bash
   MUMBAI_DATA_DIR=data MUMBAI_OUTPUT_DIR=output python run_pipeline_no_backtest.py --pipeline mumbai_pm25_pipeline_v6.py --out output/forecast.csv --seeds 42,7,2026,1,99 --short-seeds 42,7
   ```
4. Compare with the submitted file:
   ```bash
   cmp output/submission.csv submission_v6_10Nov.csv && echo identical
   ```
   On Linux x86-64 with AVX-512 the result is byte-for-byte identical; elsewhere it differs only in the last decimals.
   See section 10 of [SOLUTION.md](SOLUTION.md).

The full notebook (`mumbai_pm25_pipeline_v6.ipynb`, or the same code as `mumbai_pm25_pipeline_v6.py`) also runs the
rolling backtest and takes about 80 minutes.

## Files

| File | What it is |
|---|---|
| `mumbai_pm25_pipeline_v6.py` / `.ipynb` | The complete pipeline: data, features, training, backtest, final fit, submission |
| `run_pipeline_no_backtest.py` | The runner that produced the submitted file (skips the backtest, which doesn't change the forecast) |
| `requirements.txt` | Exact library versions |
| `submission_v6_10Nov.csv` | The winning submission |
| `forecast_detail_v6_10Nov.csv` | The same forecast with station, hour and horizon |
| `log_v6_10Nov.txt`, `log_full_notebook.txt` | Logs of the submission run and of a full notebook run |
| `SOLUTION.md`, `Documentation_v6.pdf` | Full documentation, as submitted for code review |
| `architecture.png` | Pipeline diagram |
| `data/` | Where the Zindi files go (not included) |
| `LICENSE` | MIT License |

## Author

Abhishek Singh. An AI coding assistant was used while writing and documenting the code.

## License

The code is released under the [MIT License](LICENSE). The competition data is not covered: it belongs to Zindi and
its partners and must be downloaded from Zindi under the competition rules.
