# %% [markdown]
# # Mumbai PM2.5 Forecasting — Competition Pipeline
#
# **Approach:** direct multi-horizon gradient boosting. Every training row is
# *(series, forecast origin, horizon h)*: features use only data up to the origin,
# the target is PM2.5 at origin + h. This mirrors the live test: the private window
# (11–12 Nov) is forecast from the last released Train data, i.e. several days ahead.
#
# **What you get per run** (in `OUTPUT_DIR/runs/<run_id>/`):
# - `config.json` — every setting of the run
# - `fold_scores.csv` — RMSE per backtest fold × model
# - `oof_predictions.csv` — every validation record (station, time, horizon, actual, each model's prediction)
# - `test_predictions.csv` — every test row with origin, horizon, scoring block and each model's prediction
# - `feature_importance.csv`, `submission_<run_id>.csv`
# - `OUTPUT_DIR/experiments.csv` — one line per run (master log); `OUTPUT_DIR/leaderboard_log.csv` — fill in public LB scores
#
# Edit only the **CONFIG** cell between experiments.

# %%
import os, sys, json, time, glob, zipfile, hashlib, shutil, subprocess, warnings, random
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

# %% [markdown]
# ## CONFIG — change things here, give each experiment a new RUN_NAME + NOTES

# %%
CONFIG = dict(
    RUN_NAME="v6_shrink_k",
    NOTES="v5 + model deviations from the baseline scaled by horizon (k), from a dense 365-origin backtest; alpha stays 0.5",
    SEED=42,
    FAST_MODE=False,            # True = fewer folds/trees for quick iteration

    # ---------- data ----------
    USE_HIST_2024_TARGET_STATIONS=True,   # 2024 XKDR data for the same 4 station names
    USE_HIST_2024_OTHER_STATIONS=True,    # other Mumbai stations in 2024 (extra training series)
    USE_HIST_2018_2020=False,             # older CPCB data (different stations, different era)
    USE_OTHER_STATIONS_2025_2026=True,    # auxiliary stations (only feed the city-mean feature)
    USE_CLIMATOLOGY=True,       # multi-year city seasonal curve (2018-20, 2024, 2025-26), leave-target-year-out
    SEASONAL_ALPHA=0.5,         # alpha 1.0 was tested in v6 (helps Nov-2025 in the dense backtest, but that's one season and
                                # it hurt the live 1-2 Nov check: 6.53 -> 6.78), so it stays 0.5         # post-hoc: blend *= clim_ratio**alpha. 0.5 = mild November hedge (CV: Nov-2025 53.9->53.2, 2026 13.2->13.4); 0 = off
    # v5: since 26 Oct 2026 the source drops the 23:00 and 00:00 hours every day, so those hours have no recent
    # same-hour data and the model over-predicts them (~+20 ug/m3). Where that happens, re-draw them as a straight
    # line between the same station's 22:00 and 01:00 predictions (history: real 23:00/00:00 sit on that line).
    FIX_MISSING_HOURS=True,
    # v6: the models' deviation from the baseline is too large at multi-day horizons. Forecast = base + k(h) x (models - base).
    # k fitted by least squares on a dense rolling backtest (365 daily origins Nov 2025-Oct 2026, spikes > 300 excluded);
    # stable across halves of the year (e.g. 61-120 h: 0.56 / 0.57). Time-split check: RMSE 13.08 -> 12.87 and 38.64 -> 37.01.
    SHRINK_K=[(6, 1.00), (24, 0.84), (60, 0.67), (120, 0.56), (192, 0.57), (10 ** 6, 0.58)],   # (max horizon h, k)
    FIX_HOURS=(23, 0),
    DROP_ABOVE=1000.0,          # observations above this are treated as sensor errors (dropped)
    TRAIN_TARGET_CLIP=800.0,    # training targets are clipped here (features/eval keep raw)

    # ---------- training samples ----------
    SAMPLES_PER_TARGET=6,       # horizons sampled per observed target hour
    HORIZON_MIX=[(1, 48, 0.15), (24, 240, 0.65), (240, 360, 0.20)],  # (low, high, weight)
    # v3: short-horizon specialist. Rows forecast <= SHORT_H_MAX hours ahead are predicted by models
    # trained only on short horizons (backtest at 0-day gap: 2026 RMSE 14.2 -> 13.2). Longer rows use the main models.
    USE_SHORT_MODEL=True,
    SHORT_H_MAX=60,
    SHORT_HORIZON_MIX=[(1, 60, 1.0)],
    SHORT_FINAL_SEEDS=[42, 7],
    W_TARGET_STATION=1.0,       # sample weight: the 4 scored stations
    W_OTHER_STATION=0.3,        # sample weight: auxiliary/history stations
    MIN_TRAIN_DATE="2023-12-01",

    # ---------- validation (rolling-origin backtests) ----------
    EVAL_GAP_DAYS=3,            # days between forecast origin and the 2-day eval window
    EVAL_DAYS=2,
    FOLD_ORIGINS=[              # origin = end of the data the model is allowed to see (IST)
        "2025-10-15", "2025-11-05", "2025-11-12", "2025-11-19", "2025-12-10",
        "2026-01-14", "2026-02-11", "2026-10-10", "2026-10-17", "2026-10-26",
    ],

    # ---------- models ----------
    # <algo>_<target>: algo in lgb|xgb|cat ; target in raw|log|diff|ldiff
    #   diff  = predict y - base           (base = recent level, see BASE below)
    #   ldiff = predict log1p(y) - log1p(base)
    MODELS=["lgb_diff", "lgb_ldiff", "xgb_diff", "cat_diff"],
    FINAL_SEEDS=[42, 7, 2026, 1, 99],  # final fit is averaged over these seeds (more = more stable, slower)
    BASE_W_HOD7=0.5,            # base = w*same-hour-7d-mean + (1-w)*7d-mean at origin
    # features removed from the model (calendar/"last year" features overfit with <2 years of data)
    DROP_FEATURES=["doy_sin", "doy_cos", "month", "ly_c15", "ly_c15_at_origin", "ly_change", "ly_hod7",
                   "city_ly_c15", "city_ly_change", "diwali_d",
                   "clim_t", "clim_ratio"],   # climatology is used post-hoc (SEASONAL_ALPHA), not as a tree feature
    BLEND_INCLUDE_REFS=True,    # let the blender also use the simple baselines (shrinkage)
    N_ESTIMATORS=1200,
    LEARNING_RATE=0.03,
    USE_GPU="auto",             # "auto" | True | False (XGBoost + CatBoost use GPU; LightGBM stays on CPU)
    BLEND="mean",               # "mean" (robust, recommended) | "convex" (weights fit on OOF of BLEND_FIT_FROM folds)
    BLEND_FIT_FROM="2026-01-01",
    HEADLINE_FOLDS_FROM="2026-01-01",   # headline CV = mean RMSE of folds from this date (2025 Oct-Nov folds are spike-dominated)

    # ---------- events ----------
    # Lakshmi Puja dates. 2026 = 8 Nov (verify!). Used as "days from Diwali" feature.
    DIWALI={2018: "2018-11-07", 2019: "2019-10-27", 2020: "2020-11-14", 2021: "2021-11-04",
            2022: "2022-10-24", 2023: "2023-11-12", 2024: "2024-11-01", 2025: "2025-10-21",
            2026: "2026-11-08"},
)
# optional overrides for quick experiments: MUMBAI_CONFIG='{"FAST_MODE": true}'
CONFIG.update(json.loads(os.environ.get("MUMBAI_CONFIG", "{}")))
if CONFIG["FAST_MODE"]:
    CONFIG["N_ESTIMATORS"] = 300
    CONFIG["LEARNING_RATE"] = 0.08
    CONFIG["SAMPLES_PER_TARGET"] = 3
    CONFIG["FOLD_ORIGINS"] = CONFIG["FOLD_ORIGINS"][1::3]

# %% [markdown]
# ## Paths, seeds, GPU detection

# %%
def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); os.environ["PYTHONHASHSEED"] = str(seed)
seed_everything(CONFIG["SEED"])

ON_KAGGLE = Path("/kaggle/input").exists()

def find_data_dir():
    roots = [Path("/kaggle/input")] if ON_KAGGLE else [Path("."), Path("data"), Path("..")]
    env = os.environ.get("MUMBAI_DATA_DIR")
    if env:
        roots.insert(0, Path(env))
    for root in roots:
        hits = sorted(root.rglob("Train.csv")) if root.exists() else []
        if hits:
            return hits[0].parent
    raise FileNotFoundError("Train.csv not found. Set MUMBAI_DATA_DIR or add the dataset to the notebook.")

DATA_DIR = find_data_dir()
OUTPUT_DIR = Path("/kaggle/working") if ON_KAGGLE else Path(os.environ.get("MUMBAI_OUTPUT_DIR", "output"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def gpu_available():
    if CONFIG["USE_GPU"] is False:
        return False
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
        ok = out.returncode == 0 and "GPU" in out.stdout
    except Exception:
        ok = False
    if CONFIG["USE_GPU"] is True and not ok:
        print("WARNING: USE_GPU=True but no GPU found, falling back to CPU")
    return ok

GPU = gpu_available()
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + CONFIG["RUN_NAME"]
RUN_DIR = OUTPUT_DIR / "runs" / RUN_ID
RUN_DIR.mkdir(parents=True, exist_ok=True)
print(f"DATA_DIR={DATA_DIR}\nRUN_DIR={RUN_DIR}\nGPU={GPU}")

# Carry the master experiment log across Kaggle sessions: if a previous version's
# output is attached as input, copy its experiments.csv / leaderboard_log.csv.
for name in ["experiments.csv", "leaderboard_log.csv"]:
    if not (OUTPUT_DIR / name).exists() and ON_KAGGLE:
        prev = sorted(Path("/kaggle/input").rglob(name))
        if prev:
            shutil.copy(prev[0], OUTPUT_DIR / name)
            print(f"restored {name} from {prev[0]}")

# %% [markdown]
# ## Load data

# %%
IST = "Asia/Kolkata"

def to_ist_naive(s):
    return pd.to_datetime(s, utc=True).dt.tz_convert(IST).dt.tz_localize(None)

train_raw = pd.read_csv(DATA_DIR / "Train.csv", dtype={"location_id": str, "sensor_id": str})
test = pd.read_csv(DATA_DIR / "Test.csv", dtype={"ID": str, "location_id": str, "sensor_id": str})
sample = pd.read_csv(DATA_DIR / "SampleSubmission.csv", dtype={"ID": str})
stations = pd.read_csv(DATA_DIR / "Stations.csv", dtype={"location_id": str, "selected_sensor": str})
assert test["ID"].tolist() == sample["ID"].tolist()

# Train timestamps mark the END of the hour -> use the START hour everywhere.
train_raw["t"] = to_ist_naive(train_raw["timestamp_ist"]) - pd.Timedelta(hours=1)
test["t"] = to_ist_naive(test["target_start_ist"])
STATION_NAME = stations.set_index("location_id")["station_name"].to_dict()
TARGET_KEYS = ["S_" + x for x in stations["location_id"]]
DATA_END = train_raw["t"].max()
print(f"Train rows: {len(train_raw):,} | last train hour (start): {DATA_END}")
print(test.groupby("scoring_block")["t"].agg(["min", "max", "size"]))

def find_history_dir():
    hits = sorted(DATA_DIR.parent.rglob("History_Mumbai_2024.csv*")) if ON_KAGGLE else []
    hits += sorted(DATA_DIR.rglob("History_Mumbai_2024.csv*"))
    if hits:
        return hits[0].parent
    zp = sorted(DATA_DIR.rglob("AdditionalHistory.zip"))
    if zp:
        dest = OUTPUT_DIR / "_history"
        dest.mkdir(exist_ok=True)
        with zipfile.ZipFile(zp[0]) as z:
            z.extractall(dest)
        return dest
    return None

HIST_DIR = find_history_dir()
print("History dir:", HIST_DIR)

# %% [markdown]
# ## Build one long table: series, hour-start (IST), y

# %%
frames = []
tr = train_raw[["location_id", "t", "pm25"]].rename(columns={"pm25": "y"})
tr["series"] = "S_" + tr["location_id"]
frames.append(tr[["series", "t", "y"]].assign(src="train"))

name_to_key = {v: "S_" + k for k, v in STATION_NAME.items()}

if HIST_DIR is not None and (CONFIG["USE_HIST_2024_TARGET_STATIONS"] or CONFIG["USE_HIST_2024_OTHER_STATIONS"]):
    h = pd.read_csv(next(HIST_DIR.glob("History_Mumbai_2024.csv*")))
    h["t"] = to_ist_naive(h["timestamp_ist"]).dt.floor("h")
    h["y"] = h["value"]
    is_target = h["station_name"].isin(name_to_key)
    h["series"] = np.where(is_target, h["station_name"].map(name_to_key), "H24_" + h["station_id"].astype(str))
    keep = (is_target & CONFIG["USE_HIST_2024_TARGET_STATIONS"]) | (~is_target & CONFIG["USE_HIST_2024_OTHER_STATIONS"])
    frames.append(h.loc[keep, ["series", "t", "y"]].assign(src="hist2024"))

if HIST_DIR is not None and CONFIG["USE_HIST_2018_2020"]:
    h = pd.read_csv(next(HIST_DIR.glob("History_Mumbai_2018_2020.csv*")))
    h["t"] = pd.to_datetime(h["Datetime"])
    h = h.rename(columns={"PM2.5": "y"})
    h["series"] = "H18_" + h["StationId"].astype(str)
    frames.append(h[["series", "t", "y"]].assign(src="hist2018"))

if HIST_DIR is not None and CONFIG["USE_OTHER_STATIONS_2025_2026"]:
    h = pd.read_csv(next(HIST_DIR.glob("Other_Mumbai_Stations_2025_2026.csv*")))
    h["t"] = to_ist_naive(h["timestamp_ist"]) - pd.Timedelta(hours=1)
    h["series"] = "O_" + h["location_id"].astype(str)
    h = h.rename(columns={"mean": "y"})
    frames.append(h[["series", "t", "y"]].assign(src="other2526"))

obs = pd.concat(frames, ignore_index=True)
obs = obs[(obs["t"] >= CONFIG["MIN_TRAIN_DATE"]) & obs["y"].notna() & (obs["y"] >= 0)]
n_drop = int((obs["y"] > CONFIG["DROP_ABOVE"]).sum())
obs = obs[obs["y"] <= CONFIG["DROP_ABOVE"]]
obs = obs.groupby(["series", "t"], as_index=False)["y"].mean()
print(f"observations: {len(obs):,} in {obs['series'].nunique()} series (dropped {n_drop} > {CONFIG['DROP_ABOVE']})")
print(obs.groupby(obs["series"].str.split("_").str[0])["y"].agg(["size", "mean"]))

# %% [markdown]
# ## Multi-year seasonal climatology (city level, leave-target-year-out)
# For a target in year Y, the curve is built from all OTHER years, so backtests stay honest.
# `clim_ratio` = typical level on the target date / typical level on the origin date.

# %%
def build_climatology():
    parts = [obs[["t", "y"]]]
    if HIST_DIR is not None and not CONFIG["USE_HIST_2018_2020"]:
        try:
            h = pd.read_csv(next(HIST_DIR.glob("History_Mumbai_2018_2020.csv*")), usecols=["Datetime", "PM2.5"])
            h = h.rename(columns={"Datetime": "t", "PM2.5": "y"}); h["t"] = pd.to_datetime(h["t"])
            parts.append(h[(h["y"] >= 0) & (h["y"] <= CONFIG["DROP_ABOVE"])])
        except StopIteration:
            pass
    a = pd.concat(parts, ignore_index=True)
    daily = np.log1p(a.groupby(a["t"].dt.normalize())["y"].median())
    years = sorted(set(daily.index.year))
    M = pd.DataFrame(np.nan, index=years, columns=range(1, 367))
    for y in years:
        d = daily[daily.index.year == y]
        if len(d) < 120:
            continue
        s_ = pd.Series(d.values, index=d.index.dayofyear).reindex(range(1, 367))
        M.loc[y] = s_.rolling(15, center=True, min_periods=5).mean().values
    M = M.dropna(how="all")
    excl = {}
    for y in range(min(years), max(years) + 2):
        others = M.drop(index=[y], errors="ignore")
        # de-mean each year so the curve captures SHAPE, not year-level differences
        shape = others.sub(others.mean(axis=1), axis=0)
        excl[y] = shape.mean(axis=0).interpolate(limit_direction="both").values
    print("climatology years:", list(M.index))
    return excl

CLIM = build_climatology() if CONFIG["USE_CLIMATOLOGY"] else None

def clim_lookup(target_year, doy):
    out = np.empty(len(doy), dtype=np.float32)
    for y in np.unique(target_year):
        m = target_year == y
        curve = CLIM.get(int(y), CLIM[max(CLIM)])
        out[m] = curve[np.clip(doy[m], 1, 366) - 1]
    return out

# %% [markdown]
# ## Hourly grid + origin features (all computed with data ≤ that hour only)

# %%
T0 = pd.Timestamp(CONFIG["MIN_TRAIN_DATE"]) - pd.Timedelta(days=400)  # room for last-year lookups
T1 = max(test["t"].max(), DATA_END) + pd.Timedelta(hours=1)
NT = int((T1 - T0) / pd.Timedelta(hours=1)) + 1
SERIES = sorted(obs["series"].unique())
SIDX = {s: i for i, s in enumerate(SERIES)}

def tindex(ts):
    return ((pd.to_datetime(ts) - T0) / pd.Timedelta(hours=1)).astype(int)

Y = np.full((len(SERIES), NT), np.nan, dtype=np.float32)
Y[obs["series"].map(SIDX).values, tindex(obs["t"]).values] = obs["y"].values

def rolling_stat(arr, win, stat="mean", minp=None):
    df = pd.DataFrame(arr.T)
    r = df.rolling(win, min_periods=minp or max(1, win // 4))
    return getattr(r, stat)().values.T.astype(np.float32)

def hod_mean(arr, k):
    """mean of the same hour-of-day over the last k days (incl. current hour)."""
    s = np.zeros_like(arr); c = np.zeros_like(arr)
    for i in range(k):
        sh = np.full_like(arr, np.nan); sh[:, 24 * i:] = arr[:, :arr.shape[1] - 24 * i]
        m = ~np.isnan(sh); s[m] += sh[m]; c[m] += 1
    with np.errstate(invalid="ignore"):
        return np.where(c > 0, s / c, np.nan).astype(np.float32)

def last_valid_and_age(arr):
    idx = np.where(~np.isnan(arr), np.arange(arr.shape[1])[None, :], -1)
    idx = np.maximum.accumulate(idx, axis=1)
    last = np.take_along_axis(arr, np.maximum(idx, 0), axis=1)
    last[idx < 0] = np.nan
    age = np.where(idx >= 0, np.arange(arr.shape[1])[None, :] - idx, np.nan).astype(np.float32)
    return last.astype(np.float32), age

t_start = time.time()
F = {}  # origin features, each [series, time]
F["last"], F["age"] = last_valid_and_age(Y)
for w in [3, 6, 24, 72, 168, 336, 720]:
    F[f"m{w}"] = rolling_stat(Y, w)
for w in [24, 168]:
    F[f"s{w}"] = rolling_stat(Y, w, "std")
F["max24"] = rolling_stat(Y, 24, "max")
F["n168"] = rolling_stat(~np.isnan(Y) * 1.0, 168, "sum", minp=1)
for k in [3, 7, 14, 28]:
    F[f"hod{k}"] = hod_mean(Y, k)
# centred 15-day mean (for "same time last year" lookups only; never used at the origin itself)
C15 = pd.DataFrame(Y.T).rolling(360, min_periods=48, center=True).mean().values.T.astype(np.float32)
LYHOD = hod_mean(Y, 7)  # will be looked up at (target - 364d + 3d) => centred 7-day same-hour mean

# city-level mean across all series present at each hour
with np.errstate(invalid="ignore"):
    CITY = np.nanmean(np.where(np.isnan(Y), np.nan, Y), axis=0, keepdims=True)
CITYF = {f"city_m{w}": rolling_stat(CITY, w)[0] for w in [24, 168, 720]}
CITY_C15 = pd.Series(CITY[0]).rolling(360, min_periods=48, center=True).mean().values.astype(np.float32)
print(f"feature grids built in {time.time() - t_start:.1f}s; grid = {Y.shape}")

DIWALI = {y: pd.Timestamp(d) for y, d in CONFIG["DIWALI"].items()}
def days_from_diwali(ts):
    ts = pd.to_datetime(ts)
    out = np.full(len(ts), np.nan)
    for y, d in DIWALI.items():
        dd = (ts.dt.normalize() - d).dt.days.values
        out = np.where(np.abs(dd) < np.nan_to_num(np.abs(out), nan=1e9), dd, out)
    return np.clip(out, -30, 30)

STATION_CODE = {k: i for i, k in enumerate(TARGET_KEYS)}
YEAR_H = 364 * 24

def make_features(sidx, tidx, oidx):
    """sidx: series index, tidx: target hour index, oidx: origin hour index (data <= oidx)."""
    h = tidx - oidx
    X = {}
    for name, grid in F.items():
        X[name] = grid[sidx, oidx]
    hod_idx = tidx - 24 * np.ceil(h / 24).astype(int)          # latest same-hour slot <= origin
    for k in [3, 7, 14, 28]:
        X[f"t_hod{k}"] = F[f"hod{k}"][sidx, hod_idx]
    X["t_hod7_ratio"] = X["t_hod7"] / (X["m168"] + 1)
    X["t_hod28_ratio"] = X["t_hod28"] / (X["m720"] + 1)
    X["trend_24_168"] = X["m24"] / (X["m168"] + 1)
    X["trend_168_720"] = X["m168"] / (X["m720"] + 1)
    ly = tidx - YEAR_H
    X["ly_c15"] = C15[sidx, ly]
    X["ly_c15_at_origin"] = C15[sidx, oidx - YEAR_H]
    X["ly_change"] = X["ly_c15"] / (X["ly_c15_at_origin"] + 1)        # seasonal change last year
    X["ly_hod7"] = LYHOD[sidx, ly + 72]
    X["city_ly_c15"] = CITY_C15[ly]
    X["city_ly_change"] = X["city_ly_c15"] / (CITY_C15[oidx - YEAR_H] + 1)
    for name, arr in CITYF.items():
        X[name] = arr[oidx]
    X["h"] = h
    tt = T0 + pd.to_timedelta(tidx, unit="h")
    tt = pd.Series(tt)
    X["hour"] = tt.dt.hour.values
    X["dow"] = tt.dt.dayofweek.values
    doy = tt.dt.dayofyear.values
    X["doy_sin"] = np.sin(2 * np.pi * doy / 365.25); X["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    X["month"] = tt.dt.month.values
    X["diwali_d"] = days_from_diwali(tt)
    if CLIM is not None:
        to = pd.Series(T0 + pd.to_timedelta(oidx, unit="h"))
        ty = tt.dt.year.values
        c_t = clim_lookup(ty, tt.dt.dayofyear.values); c_o = clim_lookup(ty, to.dt.dayofyear.values)
        X["clim_t"] = c_t
        X["clim_ratio"] = np.exp(c_t - c_o)
    X["station"] = np.array([STATION_CODE.get(SERIES[s], len(STATION_CODE)) for s in sidx])
    X = pd.DataFrame(X)
    X["base"] = make_base(X)
    return X

def make_base(X):
    """robust recent level used as baseline for diff targets and the reference forecast."""
    m168 = X["m168"].fillna(X["m720"]).fillna(X["last"]).fillna(X["city_m168"])
    hod = X["t_hod7"].fillna(X["t_hod14"]).fillna(X["t_hod28"]).fillna(m168)
    b = CONFIG["BASE_W_HOD7"] * hod + (1 - CONFIG["BASE_W_HOD7"]) * m168
    return b.fillna(30.0).clip(lower=0)

# %% [markdown]
# ## Training samples (random horizons per observed target hour)

# %%
rng = np.random.default_rng(CONFIG["SEED"])
obs_s, obs_t = np.where(~np.isnan(Y))
first_obs = np.array([np.argmax(~np.isnan(Y[i])) for i in range(len(SERIES))])

def sample_horizons(n, mix, rng):
    lows, highs, ws = zip(*mix)
    comp = rng.choice(len(ws), size=n, p=np.array(ws) / sum(ws))
    return rng.integers(np.array(lows)[comp], np.array(highs)[comp] + 1)

is_target_series = np.array([s in STATION_CODE for s in SERIES])
is_feature_only = np.array([s.startswith("O_") for s in SERIES])   # aux stations: city-mean only
mask = ~is_feature_only[obs_s] & (obs_t >= tindex(pd.Series([pd.Timestamp(CONFIG["MIN_TRAIN_DATE"])]))[0])

def build_training_set(mix, rng):
    """one row per (observed target hour, sampled horizon); features from data <= origin only."""
    s_rep = np.repeat(obs_s[mask], CONFIG["SAMPLES_PER_TARGET"])
    t_rep = np.repeat(obs_t[mask], CONFIG["SAMPLES_PER_TARGET"])
    o_rep = t_rep - sample_horizons(len(t_rep), mix, rng)
    ok = o_rep >= first_obs[s_rep] + 24
    s_rep, t_rep, o_rep = s_rep[ok], t_rep[ok], o_rep[ok]
    ok = ~np.isnan(F["last"][s_rep, o_rep]) & (F["age"][s_rep, o_rep] <= 24 * 7)
    s_rep, t_rep, o_rep = s_rep[ok], t_rep[ok], o_rep[ok]
    T_ = make_features(s_rep, t_rep, o_rep)
    T_["y"] = Y[s_rep, t_rep]
    T_["sidx"], T_["tidx"], T_["oidx"] = s_rep, t_rep, o_rep
    T_["w"] = np.where(is_target_series[s_rep], CONFIG["W_TARGET_STATION"], CONFIG["W_OTHER_STATION"])
    return T_

t_start = time.time()
TR = build_training_set(CONFIG["HORIZON_MIX"], rng)
FEATURES = [c for c in TR.columns if c not in ("y", "sidx", "tidx", "oidx", "w") and c not in CONFIG["DROP_FEATURES"]]
print(f"training samples (main): {len(TR):,}  features: {len(FEATURES)}  ({time.time() - t_start:.1f}s)")
TR_S = None
if CONFIG["USE_SHORT_MODEL"]:
    TR_S = build_training_set(CONFIG["SHORT_HORIZON_MIX"], np.random.default_rng(CONFIG["SEED"] + 1))
    print(f"training samples (short-horizon specialist, h <= {CONFIG['SHORT_H_MAX']}): {len(TR_S):,}")

# %% [markdown]
# ## Models (GPU for XGBoost / CatBoost when available)

# %%
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

def to_target(y, base, transform):
    if transform == "raw": return y
    if transform == "log": return np.log1p(y)
    if transform == "diff": return y - base
    if transform == "ldiff": return np.log1p(y) - np.log1p(base)
    raise ValueError(transform)

def from_target(p, base, transform):
    if transform == "raw": return p
    if transform == "log": return np.expm1(p)
    if transform == "diff": return p + base
    if transform == "ldiff": return np.expm1(p + np.log1p(base))

def fit_predict(model_name, Xtr, ytr, wtr, Xte, base_tr, base_te, seed=None):
    algo, transform = model_name.split("_")
    ytr = np.clip(ytr, 0, CONFIG["TRAIN_TARGET_CLIP"])
    yt = to_target(ytr, base_tr, transform)
    n, lr = CONFIG["N_ESTIMATORS"], CONFIG["LEARNING_RATE"]
    seed = CONFIG["SEED"] if seed is None else seed
    imp = None
    if algo == "lgb":
        m = lgb.LGBMRegressor(n_estimators=n, learning_rate=lr, num_leaves=63, min_child_samples=50,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                              random_state=seed, deterministic=True, force_row_wise=True, verbose=-1)
        m.fit(Xtr, yt, sample_weight=wtr, categorical_feature=["station"] if "station" in Xtr else "auto")
        p = m.predict(Xte); imp = dict(zip(Xtr.columns, m.booster_.feature_importance("gain")))
    elif algo == "xgb":
        m = xgb.XGBRegressor(n_estimators=n, learning_rate=lr, max_depth=7, min_child_weight=20,
                             subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0, tree_method="hist",
                             device="cuda" if GPU else "cpu", random_state=seed, n_jobs=-1)
        m.fit(Xtr, yt, sample_weight=wtr)
        p = m.predict(Xte)
    elif algo == "cat":
        m = CatBoostRegressor(iterations=n, learning_rate=lr * 2, depth=8, loss_function="RMSE",
                              random_seed=seed, verbose=0, task_type="GPU" if GPU else "CPU",
                              thread_count=-1)
        m.fit(Xtr, yt, sample_weight=wtr)
        p = m.predict(Xte)
    else:
        raise ValueError(model_name)
    p = from_target(p, base_te, transform)
    return np.clip(p, 0, None), imp

def rmse(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))

# %% [markdown]
# ## Rolling-origin backtest (each fold: train on targets < origin, forecast a 2-day window after a gap)

# %%
oof_rows, fold_rows = [], []
t_start = time.time()
for fo in CONFIG["FOLD_ORIGINS"]:
    origin = pd.Timestamp(fo) - pd.Timedelta(hours=1)          # last hour the model may see
    oi = int(tindex(pd.Series([origin]))[0])
    ev0 = pd.Timestamp(fo) + pd.Timedelta(days=CONFIG["EVAL_GAP_DAYS"])
    e0 = int(tindex(pd.Series([ev0]))[0]); e1 = e0 + 24 * CONFIG["EVAL_DAYS"]
    ev_s, ev_t = [], []
    for k in TARGET_KEYS:
        si = SIDX[k]
        tt = np.arange(e0, e1)
        tt = tt[~np.isnan(Y[si, tt])]
        ev_s += [si] * len(tt); ev_t += list(tt)
    if not ev_t:
        print(f"fold {fo}: no eval data, skipped"); continue
    ev_s, ev_t = np.array(ev_s), np.array(ev_t)
    XE = make_features(ev_s, ev_t, np.full(len(ev_t), oi))
    yE = Y[ev_s, ev_t]
    trm = TR["tidx"].values <= oi
    Xtr, ytr, wtr = TR.loc[trm, FEATURES], TR.loc[trm, "y"].values, TR.loc[trm, "w"].values
    fold_oof = pd.DataFrame({"fold": fo, "station": [SERIES[s] for s in ev_s],
                             "t": T0 + pd.to_timedelta(ev_t, unit="h"), "h": ev_t - oi, "y": yE})
    # simple references
    fold_oof["ref_base"] = XE["base"].values
    fold_oof["ref_hod7"] = XE["t_hod7"].fillna(XE["base"]).values
    fold_oof["clim_ratio"] = XE["clim_ratio"].values if CLIM is not None else 1.0
    fold_oof["ref_clim"] = fold_oof["ref_base"] * fold_oof["clim_ratio"]
    for mn in CONFIG["MODELS"]:
        fold_oof[mn], _ = fit_predict(mn, Xtr, ytr, wtr, XE[FEATURES], TR.loc[trm, "base"].values, XE["base"].values)
    short = (fold_oof["h"].values <= CONFIG["SHORT_H_MAX"]) if TR_S is not None else np.zeros(len(fold_oof), bool)
    fold_oof["model_used"] = np.where(short, "short", "main")
    if short.any():
        trs = TR_S["tidx"].values <= oi
        for mn in CONFIG["MODELS"]:
            ps, _ = fit_predict(mn, TR_S.loc[trs, FEATURES], TR_S.loc[trs, "y"].values, TR_S.loc[trs, "w"].values,
                                XE.loc[short, FEATURES], TR_S.loc[trs, "base"].values, XE.loc[short, "base"].values)
            fold_oof.loc[short, mn] = ps
    row = {"fold": fo, "n_short": int(short.sum()), "n_eval": len(yE), "n_train": int(trm.sum()), "y_mean": float(yE.mean())}
    for c in ["ref_base", "ref_hod7", "ref_clim"] + CONFIG["MODELS"]:
        row[c] = rmse(yE, fold_oof[c])
    row["mean_blend"] = rmse(yE, fold_oof[CONFIG["MODELS"]].mean(axis=1))
    fold_rows.append(row); oof_rows.append(fold_oof)
    print(f"fold {fo}: " + "  ".join(f"{k}={v:.2f}" for k, v in row.items() if isinstance(v, float) and k != "y_mean")
          + f"  [{time.time() - t_start:.0f}s]")

OOF = pd.concat(oof_rows, ignore_index=True)
FOLDS = pd.DataFrame(fold_rows)

# %% [markdown]
# ## Blend weights + CV summary

# %%
from scipy.optimize import minimize
M = CONFIG["MODELS"]
BLEND_COLS = M + (["ref_base", "ref_hod7", "ref_clim"] if CONFIG["BLEND_INCLUDE_REFS"] else [])

def shrink_k(h):
    """per-row scale factor k for the deviation from the baseline, by forecast horizon h (hours)."""
    h = np.asarray(h); k = np.ones(len(h))
    lo = 0
    for hi, kk in CONFIG["SHRINK_K"]:
        k[(h > lo) & (h <= hi)] = kk; lo = hi
    return k

def fit_convex(P, y, fold):
    """weights >= 0, sum 1; objective = mean of per-fold RMSE (each fold counts equally)."""
    folds = [fold == f for f in np.unique(fold)]
    def obj(w):
        p = P @ w
        return np.mean([np.sqrt(np.mean((y[m] - p[m]) ** 2)) for m in folds])
    k = P.shape[1]
    r = minimize(obj, np.ones(k) / k, method="SLSQP", bounds=[(0, 1)] * k,
                 constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    return r.x if r.success else np.ones(k) / k

if CONFIG["BLEND"] == "convex" and len(BLEND_COLS) > 1:
    fm = (OOF["fold"] >= CONFIG["BLEND_FIT_FROM"]).values
    w = fit_convex(OOF.loc[fm, BLEND_COLS].values, OOF.loc[fm, "y"].values, OOF.loc[fm, "fold"].values)
else:
    w = np.array([1.0 / len(M) if c in M else 0.0 for c in BLEND_COLS])
w = np.where(w < 1e-3, 0, w); w = w / w.sum()
BLEND_W = {c: float(round(x, 4)) for c, x in zip(BLEND_COLS, w)}
_mix = OOF[BLEND_COLS].values @ w
OOF["blend"] = (OOF["ref_base"].values + shrink_k(OOF["h"].values) * (_mix - OOF["ref_base"].values)) * OOF["clim_ratio"].values ** CONFIG["SEASONAL_ALPHA"]
FOLDS["blend"] = OOF.groupby("fold", sort=False).apply(lambda d: rmse(d["y"], d["blend"])).values

cols = ["ref_base", "ref_hod7", "ref_clim"] + M + ["mean_blend", "blend"]
summary = pd.DataFrame({
    "mean_fold_rmse": FOLDS[cols].mean(),
    "pooled_rmse": [rmse(OOF["y"], OOF[c]) if c in OOF else np.nan for c in cols],
    "headline_recent_folds": FOLDS[FOLDS["fold"] >= CONFIG["HEADLINE_FOLDS_FROM"]][cols].mean(),
})
summary = summary[["headline_recent_folds", "mean_fold_rmse", "pooled_rmse"]]
print("\nRMSE per fold:")
print(FOLDS.set_index("fold")[cols].round(2))
print("blend weights:", BLEND_W)
print(summary.round(3))
print("\nper station (blend):")
print(OOF.groupby("station").apply(lambda d: pd.Series({"n": len(d), "rmse": rmse(d.y, d.blend), "y_mean": d.y.mean()})).round(2))

# %% [markdown]
# ## Final fit on all data → predict every test row

# %%
test_s = test["location_id"].map(lambda x: SIDX["S_" + x]).values
test_t = tindex(test["t"]).values
data_end_i = int(tindex(pd.Series([DATA_END]))[0])
test_o = np.minimum(test_t - 1, data_end_i)                    # forecast from the latest released data
XT = make_features(test_s, test_t, test_o)
pred = pd.DataFrame({"ID": test["ID"], "station": test["location_id"], "t": test["t"],
                     "scoring_block": test["scoring_block"], "origin": T0 + pd.to_timedelta(test_o, unit="h"),
                     "h": test_t - test_o})
imps = {}
Xall, yall, wall = TR[FEATURES], TR["y"].values, TR["w"].values
for mn in M:
    ps = []
    for sd in CONFIG["FINAL_SEEDS"]:
        p_, imp = fit_predict(mn, Xall, yall, wall, XT[FEATURES], TR["base"].values, XT["base"].values, seed=sd)
        ps.append(p_)
        if imp: imps[mn] = imp
    pred[mn] = np.mean(ps, axis=0)
pred["ref_base"] = XT["base"].values
pred["ref_hod7"] = XT["t_hod7"].fillna(XT["base"]).values
pred["clim_ratio"] = XT["clim_ratio"].values if CLIM is not None else 1.0
pred["ref_clim"] = pred["ref_base"] * pred["clim_ratio"]
short_t = (pred["h"].values <= CONFIG["SHORT_H_MAX"]) if TR_S is not None else np.zeros(len(pred), bool)
pred["model_used"] = np.where(short_t, "short", "main")
if short_t.any():
    for mn in M:
        ps = [fit_predict(mn, TR_S[FEATURES], TR_S["y"].values, TR_S["w"].values, XT.loc[short_t, FEATURES],
                          TR_S["base"].values, XT.loc[short_t, "base"].values, seed=sd)[0] for sd in CONFIG["SHORT_FINAL_SEEDS"]]
        pred.loc[short_t, mn] = np.mean(ps, axis=0)
print(pred.groupby(["scoring_block", "model_used"]).size().unstack(fill_value=0))
_mix = pred[BLEND_COLS].values @ w
pred["shrink_k"] = shrink_k(pred["h"].values)
pred["blend"] = np.clip((pred["ref_base"].values + pred["shrink_k"].values * (_mix - pred["ref_base"].values))
                        * pred["clim_ratio"].values ** CONFIG["SEASONAL_ALPHA"], 0, None)
if CONFIG["FIX_MISSING_HOURS"]:
    hr = pred["t"].dt.hour.values
    broken = np.isin(hr, CONFIG["FIX_HOURS"]) & XT["t_hod3"].isna().values   # no same-hour data in the last 3 days
    pred["blend_raw"] = pred["blend"]
    pred["hour_fixed"] = broken
    fixed = []
    for st_, g_ in pred.groupby("station"):
        s_ = g_.set_index("t")["blend"].copy()
        s_[g_["hour_fixed"].values] = np.nan
        s_ = s_.sort_index().interpolate(method="time", limit_direction="both")
        fixed.append(pd.Series(s_.reindex(g_["t"]).values, index=g_.index))
    pred["blend"] = pd.concat(fixed).reindex(pred.index).values
    print(f"missing-hours fix: {int(broken.sum())} rows re-drawn "
          f"(private: {int((broken & (pred['scoring_block'] == 'private').values).sum())}); "
          f"mean change on fixed rows {float((pred['blend_raw'] - pred['blend'])[broken].mean()):.1f} ug/m3")
print(pred.groupby("scoring_block")["h"].agg(["min", "max"]))
print(pred[pred.scoring_block == "private"].groupby("station")[BLEND_COLS + ["clim_ratio", "blend"]].mean().round(2))

# %% [markdown]
# ## Save submission + full tracking

# %%
sub = sample[["ID"]].copy()
sub["Target"] = sub["ID"].map(pred.set_index("ID")["blend"])
assert len(sub) == len(test) and sub["Target"].notna().all() and np.isfinite(sub["Target"]).all() and (sub["Target"] >= 0).all()
sub_name = f"submission_{RUN_ID}.csv"
sub.to_csv(RUN_DIR / sub_name, index=False)
sub.to_csv(OUTPUT_DIR / "submission.csv", index=False)       # latest run, convenient for upload

cfg_hash = hashlib.md5(json.dumps(CONFIG, sort_keys=True, default=str).encode()).hexdigest()[:8]
(RUN_DIR / "config.json").write_text(json.dumps({**CONFIG, "RUN_ID": RUN_ID, "GPU": GPU, "DATA_END": str(DATA_END),
                                                  "FEATURES": FEATURES, "BLEND_W": BLEND_W, "cfg_hash": cfg_hash},
                                                 indent=2, default=str))
FOLDS.to_csv(RUN_DIR / "fold_scores.csv", index=False)
OOF.to_csv(RUN_DIR / "oof_predictions.csv", index=False)
pred.to_csv(RUN_DIR / "test_predictions.csv", index=False)
summary.to_csv(RUN_DIR / "cv_summary.csv")
if imps:
    pd.DataFrame(imps).sort_values(list(imps)[0], ascending=False).to_csv(RUN_DIR / "feature_importance.csv")

exp_row = {"run_id": RUN_ID, "run_name": CONFIG["RUN_NAME"], "notes": CONFIG["NOTES"], "cfg_hash": cfg_hash,
           "data_end": str(DATA_END), "models": "+".join(M), "blend_w": json.dumps(BLEND_W),
           "cv_blend_mean_fold": round(float(FOLDS["blend"].mean()), 4),
           "cv_blend_pooled": round(rmse(OOF["y"], OOF["blend"]), 4),
           "cv_headline": round(float(FOLDS[FOLDS["fold"] >= CONFIG["HEADLINE_FOLDS_FROM"]]["blend"].mean()), 4),
           "cv_ref_base_headline": round(float(FOLDS[FOLDS["fold"] >= CONFIG["HEADLINE_FOLDS_FROM"]]["ref_base"].mean()), 4),
           **{f"cv_{m}": round(float(FOLDS[FOLDS["fold"] >= CONFIG["HEADLINE_FOLDS_FROM"]][m].mean()), 4) for m in M},
           "eval_gap_days": CONFIG["EVAL_GAP_DAYS"],
           "private_mean_pred": round(float(pred.loc[pred.scoring_block == "private", "blend"].mean()), 2),
           "submission_file": sub_name, "public_lb": ""}
exp_path = OUTPUT_DIR / "experiments.csv"
exp = pd.concat([pd.read_csv(exp_path), pd.DataFrame([exp_row])], ignore_index=True) if exp_path.exists() else pd.DataFrame([exp_row])
exp.to_csv(exp_path, index=False)

lb_path = OUTPUT_DIR / "leaderboard_log.csv"
if not lb_path.exists():
    pd.DataFrame(columns=["date_submitted", "submission_file", "run_id", "public_window", "public_lb", "selected_final", "comment"]).to_csv(lb_path, index=False)

print(f"saved {RUN_DIR}")
print(exp.tail(10)[["run_id", "cv_headline", "cv_ref_base_headline", "cv_blend_mean_fold", "private_mean_pred", "submission_file"]].to_string())
