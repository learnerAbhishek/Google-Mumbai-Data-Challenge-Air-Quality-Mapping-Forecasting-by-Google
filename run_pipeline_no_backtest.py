"""Runs a pipeline file cell by cell (data, features, final fit, forecast), skipping the rolling backtest (it does not
change the forecast). Writes forecast.csv (ID, location_id, t, h, Target) and submission.csv (ID, Target).

  MUMBAI_DATA_DIR=<data> MUMBAI_WEATHER_DIR=<weather> MUMBAI_OUTPUT_DIR=<out> \
  python run_pipeline_no_backtest.py --pipeline mumbai_pm25_pipeline_v11.1.py --out <dir>/forecast.csv [--seeds 42,7] [--short-seeds 42]
"""
import argparse, re, time
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--pipeline", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--seeds", default="42,7"); ap.add_argument("--short-seeds", default="42")
A = ap.parse_args(); t0 = time.time()
src = open(A.pipeline).read()
cells = [c for c in re.split(r"(?m)^(?=# %%)", src) if c.strip()]
idx = lambda title: next(i for i, c in enumerate(cells) if c.startswith("# %% [markdown]") and title in c)
i_cv, i_blend, i_final, i_save = idx("Rolling-origin backtest"), idx("Blend weights"), idx("Final fit"), idx("Save submission")
g = {"__name__": "live"}
for c in cells[:i_cv]:                                                  # data, features, training samples, models
    exec(compile(c, "pipeline", "exec"), g)
CFG = g["CONFIG"]
CFG["FINAL_SEEDS"] = [int(x) for x in A.seeds.split(",")]; CFG["SHORT_FINAL_SEEDS"] = [int(x) for x in A.short_seeds.split(",")]
CFG["RUN_NAME"] = CFG["RUN_NAME"] + "_nobacktest"
# blend definitions from the "Blend weights" cell, without the backtest summary (v10 uses the plain mean of the 6 models)
exec(compile("""
M = CONFIG["MODELS"]
BLEND_COLS = M + (["ref_base", "ref_hod7", "ref_clim"] if CONFIG["BLEND_INCLUDE_REFS"] else [])
w = np.array([1.0 / len(M) if c in M else 0.0 for c in BLEND_COLS])
def shrink_k(h):
    h = np.asarray(h); k = np.ones(len(h)); lo = 0
    for hi, kk in CONFIG["SHRINK_K"]:
        k[(h > lo) & (h <= hi)] = kk; lo = hi
    return k
""", "blend", "exec"), g)
assert g["CONFIG"]["BLEND"] == "mean", "live runner assumes the v10 mean blend"
for c in cells[i_final:i_save]:
    exec(compile(c, "pipeline", "exec"), g)
pred = g["pred"]
out = pred[["ID", "station", "t", "h", "blend"]].rename(columns={"station": "location_id", "blend": "Target"})
assert out.Target.notna().all() and np.isfinite(out.Target).all() and (out.Target >= 0).all()
Path(A.out).parent.mkdir(parents=True, exist_ok=True)
out.to_csv(A.out, index=False); out[["ID", "Target"]].to_csv(Path(A.out).with_name("submission.csv"), index=False)
print(f"forecast: {len(out)} rows, data end {g['DATA_END']}, mean {out.Target.mean():.1f} | {time.time() - t0:.0f}s")
