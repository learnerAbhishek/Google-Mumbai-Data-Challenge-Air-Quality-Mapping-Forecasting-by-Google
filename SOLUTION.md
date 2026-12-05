# Google Mumbai Data Challenge: Air Quality Mapping & Forecasting
## Code and documentation for submission `submission_v6_10Nov.csv` (ID QmJVLW9R)

The code in this folder reproduces the submitted file **exactly** (byte-for-byte, re-run and checked on 16 Nov 2026) on the
original setup: Linux x86-64 with AVX-512 and the versions in `requirements.txt`. On other processors it gives a practically
identical result (see "Results on other machines" in section 10).

---

## 1. Overview and objectives

**Problem.** Forecast hourly PM2.5 (µg/m³) at the 4 scored Mumbai stations (Malad West, Shivaji Nagar, Borivali East,
Byculla) for the hours in `Test.csv`, using only data available at the forecast time. The private leaderboard scores
11–12 November 2026 (192 hours), 16 to 63 hours after the last training hour (10 Nov, 08:00–09:00 IST).

**Solution.** A direct multi-horizon gradient-boosting forecaster: one model learns "PM2.5 *h* hours after the origin" for every
horizon *h* at once, from features computed only from data up to the origin. Four models (LightGBM ×2, XGBoost, CatBoost) are
averaged over several seeds; a short-horizon specialist handles the first 60 hours; small corrections chosen on backtests
(shrinking long-horizon deviations, a mild seasonal factor) are applied after the blend.

**Objectives and outcomes.**
- An accurate hour-by-hour forecast from 1 hour to about 11 days ahead (the Test file needs up to 255 hours), robust to the
  sensor spikes and data gaps in the Mumbai series.
- Fully reproducible: fixed seeds, pinned library versions, competition data only, CPU only.
- Simple to operate: one command produces the submission; every run logs its configuration and scores.

## 2. Architecture diagram

![Architecture](architecture.png)

```
EXTRACT                     TRANSFORM                       MODEL                            INFERENCE
Train / Test / Sample /     clean (drop >1000, clip 800)    training sets                    plain mean of 4 models
Stations.csv          ──►   hourly grid, NaN kept      ──►  main h=1..360, short h<=60  ──►  + short-horizon for h<=60
AdditionalHistory.zip ──►   33 features at each origin ──►  LightGBM x2, XGBoost, CatBoost   x k(h) shrink, seasonal factor
(Zindi files only)          (data <= origin only)           seed-averaged; 9-fold backtest   submission.csv + run logs
```

## 3. ETL process

### Extract
| Source | Format | Content |
|---|---|---|
| `Train.csv` (Zindi, final release) | CSV, 48,400 rows | hourly PM2.5 at the 4 stations up to 10 Nov 2026 08:00–09:00 IST |
| `Test.csv`, `SampleSubmission.csv` | CSV, 2,592 rows | the IDs (station × hour) to forecast |
| `Stations.csv` | CSV | station ids and selected sensors |
| `AdditionalHistory.zip` (Zindi) | zipped CSV.gz | 2024 history: for the 4 scored stations it is joined to their own series (matched by station name), for other Mumbai stations it adds extra training series; other Mumbai stations Feb 2025 – 16 Oct 2026 (used only for the city-wide mean feature and the climatology); 2018–2020 history (used only for the seasonal climatology) |

- **No other data:** no weather, no internet downloads, no external datasets.
- **Extraction:** read once from a local folder; the pipeline unpacks `AdditionalHistory.zip` into `<output>/_history` and reads
  the CSV files from there.
- **Volume:** 262,095 hourly observations in 41 series after cleaning. Frequency: one run per forecast.
- **The data folder is found automatically:** `MUMBAI_DATA_DIR`, then `.`, `./data`, `..` (or `/kaggle/input` on Kaggle).

### Transform
1. **Timestamps** are converted to IST hour starts. History files are aligned to the same hourly convention.
2. **Cleaning:**
   - values above 1,000 µg/m³ are sensor errors and are dropped;
   - negative or missing values are dropped;
   - training targets are clipped to 0–800 (features keep the raw values).
3. **Hourly grid:** 41 series × 35,665 hours (27 Oct 2022 – 21 Nov 2026; observations used from Dec 2023), with gaps kept
   as missing (no imputation). Data age and observed-hour counts are features instead.
4. **Features at each forecast origin** (33 in total), using only data up to the origin:
   - `last`, `age`: the last observation and the hours since it;
   - means over 3 h, 6 h, 24 h, 72 h, 7 d, 14 d and 30 d;
   - spread (std over 24 h and 7 d) and the 24 h maximum;
   - observed hours in the last 7 days;
   - same-hour-of-day means over 3–28 days, at the origin hour and at the target hour, and their ratios to the level;
   - trend ratios (24 h vs 7 d, 7 d vs 30 d);
   - the city-wide mean of all Mumbai stations (24 h, 7 d, 30 d);
   - horizon *h*, target hour, weekday and station;
   - `base`, the baseline value itself (see 5).

   Calendar, last-year and "days from Diwali" features exist in the code but are in `DROP_FEATURES` (they over-fitted).
5. **Baseline and targets:** `base` = 0.5 × (same hour, last 7 days) + 0.5 × (7-day mean). The models predict
   `y − base` (raw scale) or `log1p(y) − log1p(base)` (log scale).

### Load
- **In memory:** everything is held in pandas/NumPy arrays; there's no database.
- **Feature grids:** precomputed once per series as NumPy arrays indexed by hour (built in under 1 second), so
  1.5 million training rows are assembled in about 1–2 seconds.
- **Training sets** (sampled origin/horizon pairs). Every observed hour from Dec 2023 (scored stations and the 2024 history
  series; not the 2025–2026 other-station file) is used 6 times as a target, each time with a randomly drawn horizon *h*; the
  origin is then *h* hours earlier. An example is kept only if the series has at least 24 hours of data before the origin and
  its last observation at the origin is at most 7 days old. The random draws use the fixed seed 42 (43 for the short set).
  - main: 1,482,238 rows; horizons drawn 15 % from 1–48 h, 65 % from 24–240 h and 20 % from 240–360 h, so most examples
    are 1–10 days ahead, like the competition;
  - short-horizon: 1,506,336 rows, horizons 1–60 h.

## 4. Data modeling

- **Assumption:** the near future looks like the recent level and daily cycle, adjusted by what the models learn about how
  these change with horizon, season and city-wide conditions. A strong baseline plus a learned deviation is more stable than
  predicting raw values.
- **Training series:** the 4 scored stations, i.e. Train plus their own 2024 history joined by station name (sample weight
  1.0), plus the 2024 history of other Mumbai stations (weight 0.3). The 2025–2026 other-station file is not trained on; it only
  feeds the city-wide mean feature and the climatology.
- **Algorithms and hyperparameters:**

| Model | Target | Key settings |
|---|---|---|
| LightGBM | `y − base` | 1,200 trees, learning rate 0.03, 63 leaves, min 50 samples per leaf, row/column sampling 0.8/0.7, L2 1.0, `deterministic=True`; station as a categorical feature |
| LightGBM | `log1p(y) − log1p(base)` | same |
| XGBoost | `y − base` | 1,200 trees, learning rate 0.03, max depth 7, min child weight 20, row/column sampling 0.8/0.7, L2 1.0, `hist` on CPU |
| CatBoost | `y − base` | 1,200 iterations, learning rate 0.06, depth 8, RMSE loss, CPU |

All models are trained with sample weights (see above), on targets clipped to 0–800 µg/m³; no other tuning on the private window.

- **Seed averaging:**
  - final fit averaged over seeds 42, 7, 2026, 1 and 99;
  - short-horizon specialist (same 4 models, *h* ≤ 60) averaged over seeds 42 and 7.
- **Blend:** plain mean of the 4 models. A fitted (convex) blend was less stable on held-out folds.
- **Corrections after the blend** (chosen on backtests before the private window):
  - **Horizon shrink:** forecast = base + k(h) × (blend − base), with k = 1.00 (1–6 h), 0.84 (7–24 h), 0.67 (25–60 h),
    0.56 (61–120 h), 0.57 (121–192 h) and 0.58 (beyond). k was fitted on a 365-origin backtest and is nearly identical in both
    halves of the year.
  - **Seasonal factor:** forecast × `clim_ratio^0.5`. The climatology is a typical seasonal curve of the city-wide daily
    median PM2.5: one curve per year (2018–2020, 2024–2026), smoothed over 15 days, with each year's own level removed so only
    the seasonal *shape* remains, then averaged. For a target in year Y only the other years are used (leave-target-year-out),
    so backtests stay honest. `clim_ratio` = typical level on the target date / typical level on the origin date: in
    November, when pollution usually rises, it is a little above 1 (about 1.08 on average over this forecast). The exponent 0.5 makes it a mild
    nudge.
  - **23:00/00:00 fix:** since 26 Oct 2026 the data source drops the 23:00 and 00:00 hours every day, so those hours have no
    recent same-hour data and the models over-predict them (about +20 µg/m³). Where a 23:00 or 00:00 forecast has no same-hour
    data in the last 3 days, it is redrawn as a straight line between the station's neighbouring hours (as real values
    historically sit on that line). In this run: 200 rows, 16 of them in the private window, mean change −1.8 µg/m³.
  - The final forecast is clipped at 0.
- **Validation:** rolling-origin backtest. At each origin the model is refitted on data up to the origin, it forecasts, and the
  **2-day window starting 3 days later** is scored, mimicking the competition. There are 10 origins (Oct 2025 – Oct 2026);
  9 have evaluation data. Each fold refits the main and the short-horizon models (one seed). Metric: RMSE (the competition
  metric). The full notebook writes the fold scores to `fold_scores.csv` and `cv_summary.csv`.

- **Key data findings that shaped the model** (from the exploratory analysis):

| Finding | Decision |
|---|---|
| Sensor glitches up to 241,587 µg/m³ (and 99999.01) | drop > 1,000; clip training targets at 800 |
| About 95 % hourly coverage, with multi-day gaps (e.g. 24–28 Oct 2026) | hourly grid without imputation; data age and observed-hour count as features |
| Target strongly right-skewed; metric is RMSE on the raw scale | raw-scale models plus one log-scale model, averaged |
| Strong annual cycle (monsoon 10–20 µg/m³, winter 40–100) and an Oct–Nov rise | follow the current level (rolling means, `base`); mild seasonal factor |
| Clear daily cycle (night and morning high, afternoon low), different per station | hour of day and same-hour-of-day features |
| Stations move together (city-wide drivers) | city-wide mean features; other Mumbai stations as extra training series |
| Last value only helps 1 h ahead; from about 3 h on, level plus daily shape is best | predict the deviation from `base`; horizon as a feature; short-horizon specialist |
| Private window = 11–12 Nov, forecast days ahead | backtests with a 3-day gap and a 2-day window |
| Shivaji Nagar spikes of 300–900 µg/m³ (Oct–Dec 2025) | clipping; these folds reported separately, not chased |

- **Limitations.** Single-hour spikes (local burning, fireworks) cannot be forecast days ahead, and the model does not try to.
  The forecast uses no weather data, so it cannot anticipate a sudden change in wind or rain. Diwali is not modelled
  explicitly (the fireworks nights stay in the recent history). The 23:00/00:00 fix depends on the current gap in the data
  source.

## 5. Inference

- **Deployment:** batch. One command trains on all data up to the last Train hour and forecasts every Test ID, on any machine
  with Python 3.13 (CPU; 4 cores and 16 GB RAM are enough).
- **Which model forecasts what:** the short-horizon specialist predicts every hour up to 60 h ahead, and the main models the rest. In the private window, 180 of the 192 hours (16–60 h ahead) came from the specialist and 12 (61–63 h) from the main models.
- **New data:** replace `Train.csv` with a newer release and run again. The forecast origin is the last hour in Train, and the
  horizon of every Test row is computed automatically.
- **Output:**
  - `submission.csv` (ID, Target): PM2.5 in µg/m³ for each station and hour, in SampleSubmission order;
  - `forecast.csv`: the same with station, hour and horizon *h*.
- **Updates and versioning:**
  - each configuration has a `RUN_NAME`. A full-notebook run gets a time-stamped folder with `config.json` (all settings and
    a config hash), the submission, out-of-fold predictions and feature importance;
  - the full notebook adds one line per run to `experiments.csv`;
  - the runner (`run_pipeline_no_backtest.py`) writes only `forecast.csv` and `submission.csv`;
  - **retraining:** re-run on new data. The model is retrained from scratch each time (about 30–35 minutes), so there is no
    model drift to manage.

## 6. Run time

Measured on Linux, 4 vCPU, 16 GB RAM, CPU only:

| Stage | Fits | Time |
|---|---|---|
| Load data, clean, build feature grids and the two training sets | – | 5 s |
| LightGBM, raw target | 5 main (53 s each) + 2 short-horizon (49 s each) | 6.1 min |
| LightGBM, log target | 5 main (54 s each) + 2 short-horizon (53 s each) | 6.3 min |
| XGBoost | 5 main (74 s each) + 2 short-horizon (74 s each) | 8.6 min |
| CatBoost | 5 main (130 s each) + 2 short-horizon (130 s each) | 15.2 min |
| Blend, corrections, write submission | – | under 1 s |
| **`run_pipeline_no_backtest.py` (as submitted), total** | 28 model fits | **36 min** |
| Rolling backtest (full notebook only): 10 origins, 9 scored; main and short-horizon models refitted per fold (one seed) | 72 fits | 42.5 min (about 4.7 min per fold) |
| **Full notebook `mumbai_pm25_pipeline_v6.py` / `.ipynb`, total** | | **80 min** |

Peak memory: 2.7 GB.

Also measured on a laptop (Intel Core i5-8250U, 4 cores / 8 threads, 8 GB RAM, Ubuntu): the runner took
**61 minutes** (`/usr/bin/time`: 1:01:18 wall clock, CPU use 617 %), peak memory **2.4 GB**.

## 7. Performance metrics

| Metric | Value |
|---|---|
| Public leaderboard (8–10 Nov window) | **74.602** |
| Private leaderboard (11–12 Nov) | **rank #3** (Zindi's notification gave the rank only) |
| Dense backtest, 365 daily origins (≈270,000 forecast/actual pairs), RMSE May–Oct / Nov–Apr | 12.87 / 37.01 (13.08 / 38.64 without the horizon shrink) |
| Data released after the forecast was made, 1–2 Nov 2026 | RMSE 6.53 |
| Rolling backtest, 4 folds in 2026 (headline), RMSE | **15.63** vs 16.79 for the simple baseline `base` alone |
| Rolling backtest, all 9 folds, mean RMSE | 48.84 vs 48.85 (the Oct–Nov 2025 folds are dominated by Shivaji Nagar spikes of 300–900 µg/m³ that no model forecasts) |

Other checks used while building:
- RMSE by horizon, hour and station;
- bias by regime;
- the share of 2-day windows where the model beats the baseline.

Ideas that didn't help on backtests were not used, among them:
- calendar, last-year and Diwali features;
- seasonal factor 1.0;
- re-weighting the models;
- a residual model.

## 8. Error handling and logging

**Errors and checks:**
- **Missing data:** if `Train.csv` isn't found, the run stops with a clear message saying where to put the data. If
  `AdditionalHistory.zip` isn't found, the log shows `History dir: None` and the run continues without the history (see
  section 10).
- **Data checks:**
  - Test and SampleSubmission must have the same IDs in the same order (assert);
  - the submission must have one value for every ID, all finite and non-negative (assert before writing);
  - unknown model or transform names raise `ValueError`.
- **Bad sensor values:** values above 1,000 µg/m³ and negative values are removed, and the count is printed.
- **GPU:** used automatically if `nvidia-smi` finds one. If `USE_GPU=True` is set but there's no GPU, a warning is printed
  and the run falls back to CPU.

**Logging:** each stage prints its sizes and timings (rows loaded, grid size, training rows, each backtest fold's RMSE per
model with elapsed time, final fit and forecast summary). A full-notebook run also writes:
- `config.json`, `fold_scores.csv`, `cv_summary.csv`, `oof_predictions.csv`, `test_predictions.csv`, `feature_importance.csv`;
- a line in `experiments.csv`.

The runner prints the same stage logs and writes `forecast.csv` and `submission.csv`.

## 9. Maintenance and monitoring

- **Monitoring:** when new measurements arrive, score the saved `forecast.csv` against them (RMSE and bias, by station and
  horizon), and compare with the simple baseline `base`. If the model stops beating it for several days, re-check the
  data (sensor changes, gaps) and re-run the backtest.
- **Maintenance:**
  - re-run with each new data release;
  - re-fit the horizon shrink k(h) and the seasonal factor once a year on a fresh backtest;
  - review `DROP_ABOVE` / clipping if sensors change.
- **Scaling:**
  - more stations: the features are computed per series, so new stations need their data in Train and `Stations.csv`;
  - longer horizons: extend the horizon mix;
  - speed: training is linear in rows, and XGBoost/CatBoost can use a GPU (`USE_GPU`), at the cost of bit-exact
    reproducibility.
- **Lifecycle:** settings live in one CONFIG block. Each change gets a new `RUN_NAME` and is logged in `experiments.csv`, so
  every forecast can be traced to its exact configuration.

---

## 10. How to reproduce the submitted file

### Files
| File | What it is |
|---|---|
| `mumbai_pm25_pipeline_v6.py` | The complete pipeline (data, features, training, backtest, final fit, submission). |
| `mumbai_pm25_pipeline_v6.ipynb` | The same code as a notebook (identical cells). |
| `run_pipeline_no_backtest.py` | The runner used for the submitted file: runs the pipeline's cells in order but skips the backtest, which only reports validation scores and does not change the forecast. |
| `requirements.txt` | Exact library versions. |
| `submission_v6_10Nov.csv` | The submitted file. |
| `forecast_detail_v6_10Nov.csv` | The same forecast with station, hour and horizon. |
| `log_v6_10Nov.txt` | Log of the 10 Nov run. `log_full_notebook.txt`: log of the full notebook run on 16 Nov. |
| `architecture.png` | The diagram above. |

### Steps
1. Install **Python 3.13** (other versions may not install the pinned libraries, or may change the last decimals) and the requirements:
   ```bash
   pip install -r requirements.txt
   ```
2. Put the Zindi files in a folder `data/`: `Train.csv` (final release), `Test.csv`, `SampleSubmission.csv`, `Stations.csv`,
   `AdditionalHistory.zip`.
   **`AdditionalHistory.zip` must be inside `data/`** (the folder given as `MUMBAI_DATA_DIR`). The pipeline searches only that
   folder for it. If it isn't there, the run continues without the extra history and the forecast will differ. Check that an
   early line of the output reads `History dir: output/_history`, not `History dir: None`.
3. **If the machine has a GPU,** force CPU for identical numbers (no code change needed):
   ```bash
   export MUMBAI_CONFIG='{"USE_GPU": false}'
   ```
4. Run it **exactly as the submitted file was made** (about 35 minutes):
   ```bash
   MUMBAI_DATA_DIR=data MUMBAI_OUTPUT_DIR=output python run_pipeline_no_backtest.py --pipeline mumbai_pm25_pipeline_v6.py --out output/forecast.csv --seeds 42,7,2026,1,99 --short-seeds 42,7
   ```
5. Check the result. On the original setup (Linux x86-64 with AVX-512, the versions in `requirements.txt`) the file is byte-for-byte identical:
   ```bash
   cmp output/submission.csv submission_v6_10Nov.csv && echo identical
   ```
   With a different number of CPU threads, the order of parallel sums changes, so a few values can differ in the last
   floating-point digits. Tested here: 4 vs 2 threads gave 37 of 2,592 values differing by at most 4 × 10⁻¹⁴ µg/m³, and the
   192 private-window rows were identical. `cmp` then reports a difference, but the forecast is the same. Check the size of
   the difference instead:
   ```bash
   python -c "import pandas as pd; a=pd.read_csv('submission_v6_10Nov.csv'); b=pd.read_csv('output/submission.csv'); d=(a.Target-b.Target).abs(); print('same IDs:', (a.ID==b.ID).all(), '| largest difference:', d.max(), 'ug/m3')"
   ```
   A largest difference below about 1e-10 µg/m³ means the same forecast.

### Results on other machines (checked 16 Nov)

| Setup | Result |
|---|---|
| **Original setup:** Linux x86-64, Intel Xeon with **AVX-512**, Python 3.13.18, the versions in `requirements.txt` | **byte-for-byte identical**, three times: the runner, the full notebook, and a separately timed run |
| Same machine, other thread counts | 2 threads: full file identical apart from rounding noise (at most 4 × 10⁻¹⁴ µg/m³); 8 threads: both LightGBM models identical |
| Laptop: Intel i5-8250U (**no AVX-512**), same Python and library versions | LightGBM (raw), XGBoost and CatBoost **identical**; LightGBM (log target) slightly different. Final file: mean absolute difference 0.11 µg/m³ (0.15 on the 192 private rows). The laptop's `log1p` fingerprint is the same inside an Ubuntu 24.04 container, so the operating system is not the cause. |
| Original machine with AVX-512 switched off for NumPy (`NPY_ENABLE_CPU_FEATURES` limited to AVX2) | again only LightGBM (log target) differs; mean absolute difference 0.08 µg/m³ from the submitted file |
| **Kaggle** CPU notebook: Intel Xeon @ 2.20 GHz without AVX-512, 4 CPUs, Python 3.13.18, the versions in `requirements.txt` | the **same result as the line above** (largest difference 0.000014 µg/m³); 0.08 µg/m³ mean difference from the submitted file |

**Cause.** Only the log-target LightGBM model differs between machines. It is the one model that uses `np.log1p` / `np.expm1`,
and NumPy computes these with different code paths depending on the processor's instruction set. With AVX-512 it uses
vectorised routines that round a few results differently in the last bit. This is proven: limiting NumPy on the original
machine to the instructions of the laptop's processor reproduces the laptop's `log1p` fingerprint exactly. This model is also
sensitive to the tiniest input difference: a last-bit change can tip a near-tie split, and over 1,200 trees that becomes about
0.1 µg/m³. Each run is an equally valid model. The data, the cleaning, the 3 million training rows and the other three models
are identical on every machine tested. On server processors there are therefore two reproducible results: with AVX-512
(the submitted file, byte-for-byte) and without AVX-512 (Kaggle and the original machine with AVX-512 off give the same file).

**Effect on the score: negligible.** Scored against the PM2.5 later measured for 11–12 Nov (172 of the 192 hours, from
OpenAQ, the source of the competition data):

| Version | RMSE |
|---|---|
| Submitted file (Xeon, AVX-512) | 30.232 |
| Laptop run (i5, no AVX-512) | 30.262 |
| Original machine, AVX-512 switched off | 30.258 |
| Kaggle CPU notebook (no AVX-512) | 30.258 |

**For a byte-for-byte match,** use an x86-64 processor with AVX-512 (e.g. a recent Intel Xeon, common on cloud servers), Linux,
Python 3.13 and the versions in `requirements.txt`. To check which code path NumPy uses on a machine, print this fingerprint:
```bash
python -c "import numpy as np,pandas as pd,hashlib; y=pd.read_csv('data/Train.csv')['pm25'].dropna().clip(0,800).to_numpy(float); x=np.log1p(y); print('log1p', hashlib.md5(x.tobytes()).hexdigest()[:12], '| expm1', hashlib.md5(np.expm1(x/3.7).tobytes()).hexdigest()[:12])"
```
On the original setup it prints `log1p d67fa7599ffb | expm1 ba6cb8e10244`; without AVX-512 it prints
`log1p 0a31d039ffb0 | expm1 e19ef871c837`.

### Running on Kaggle (tested 16 Nov)

Two Kaggle details matter. Kaggle **unpacks zip files** uploaded to a dataset, and the input folder is **read-only**
(CatBoost writes a `catboost_info` folder in the current directory).

1. Upload to a **private** Kaggle dataset: the 4 competition CSVs, the 4 files of this folder (`mumbai_pm25_pipeline_v6.py`,
   `run_pipeline_no_backtest.py`, `requirements.txt`, `submission_v6_10Nov.csv`), and the history zip **renamed to
   `AdditionalHistory.zip.bin`** so Kaggle leaves it packed.
2. Notebook settings: Accelerator **None** (CPU), Internet **On**. In a Python cell, set `IN` to your dataset's input
   folder (shown in the notebook's Input panel); Jupyter fills it into the `!` commands below as `$IN`:
   ```python
   IN = "/kaggle/input/YOUR-DATASET"
   ```
   Then:
   ```
   !pip install -q -r $IN/requirements.txt && pip uninstall -y bottleneck numexpr
   ```
   Then **Run → Restart session**. pandas warnings about other preinstalled packages can be ignored.
3. Build a clean data folder:
   ```
   !mkdir -p /kaggle/working/data && cd $IN && cp Train.csv Test.csv SampleSubmission.csv Stations.csv /kaggle/working/data/ && cp AdditionalHistory.zip.bin /kaggle/working/data/AdditionalHistory.zip
   ```
4. Run it from the writable folder:
   ```
   !cd /kaggle/working && MUMBAI_DATA_DIR=/kaggle/working/data MUMBAI_CONFIG='{"USE_GPU": false}' python $IN/run_pipeline_no_backtest.py --pipeline $IN/mumbai_pm25_pipeline_v6.py --out /kaggle/working/out/forecast.csv --seeds 42,7,2026,1,99 --short-seeds 42,7
   ```
   Check early in the output: `observations: 262,095 in 41 series` and `training samples (main): 1,482,238`. On Kaggle
   the history is unpacked to `/kaggle/working/_history`.
5. Compare `/kaggle/working/out/submission.csv` with `submission_v6_10Nov.csv` using the check in step 5 above.

**Alternative:** run the full notebook `mumbai_pm25_pipeline_v6.ipynb` (or `python mumbai_pm25_pipeline_v6.py`) with the same
`MUMBAI_DATA_DIR`. It also runs the backtest, then writes `output/submission.csv` with the same values. Checked on 16 Nov: the full notebook's `submission.csv` is byte-for-byte identical to `submission_v6_10Nov.csv` (80 minutes on 4 CPU cores; log in `log_full_notebook.txt`).
