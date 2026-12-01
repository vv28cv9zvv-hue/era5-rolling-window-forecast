# ERA5 Rolling-Window Weather Forecasting

Can a machine-learning model learn how the weather of one fixed region evolves, and forecast the
next day from nothing but that region's recent history?

This repository contains the data, the four selected models, and a one-command script that
reproduces the 2026 test results and figures. **No GPU, no LightGBM install, no GRIB decoder is
needed** — the models are stored as plain numpy arrays.

![predictions](outputs/fig1_predictions.png)

---

## Quick start

```bash
git clone https://github.com/YOUR-USERNAME/era5-rolling-window-forecast.git
cd era5-rolling-window-forecast
pip install -r requirements.txt
python run_best_models.py
```

That is the whole procedure. It takes about 10 seconds and prints:

```
Tmax      LightGBM, T = 3   MAE 0.975  RMSE 1.257  R2 0.923  (persistence 2.090, climate 2.605)
Tmin      LightGBM, T = 7   MAE 0.806  RMSE 1.095  R2 0.958  (persistence 1.245, climate 2.019)
Humidity  LightGBM, T = 3   MAE 3.223  RMSE 4.329  R2 0.770  (persistence 5.228, climate 6.773)
Rain      LightGBM, T = 30  AUC 0.930  acc 0.868  F1 0.913  (persistence 0.820, climate 0.887)
```

and writes four figures into `outputs/`:

| file | content |
|---|---|
| `fig1_predictions.png` | predicted vs observed, three regression targets |
| `fig2_series.png` | observed and predicted daily series over the test year |
| `fig3_roc.png` | ROC curve for rain, against the two baselines |
| `fig4_scores.png` | model versus persistence and climate curve |

`outputs/metrics.csv` holds the same numbers in machine-readable form.

---

## Live demo

**https://vv28cv9zvv-hue.github.io/era5-rolling-window-forecast/**

[![demo](docs/preview.png)](https://YOUR-USERNAME.github.io/era5-rolling-window-forecast/)

An interactive playback of the 2026 test year: the 12 × 12 ERA5 grid drawn on a road map, with
three display parameters (temperature, precipitation, wind), a timeline with 4 / 10 / 24 frames
per second, and the three forecast curves tracking the playback.

---

## Results (2026 test year, 304 days)

| Target | Configuration | MAE | RMSE | MAPE (%) | R² | Persistence RMSE | Climate RMSE |
|---|---|---|---|---|---|---|---|
| Tmax | LightGBM, T = 3 | 0.975 | **1.257** | 3.76 | 0.923 | 2.090 | 2.605 |
| Tmin | LightGBM, T = 7 | 0.806 | **1.095** | 4.32 | 0.958 | 1.245 | 2.019 |
| Humidity | LightGBM, T = 3 | 3.223 | **4.329** | 4.35 | 0.770 | 5.228 | 6.773 |

MAE and RMSE are in °C for Tmax/Tmin and in percentage points for Humidity.

| Rain | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **LightGBM, T = 30** | **0.930** | 0.868 | 0.893 | 0.933 | 0.913 |
| Climate curve | 0.887 | 0.799 | 0.794 | 0.982 | 0.878 |
| Persistence | 0.820 | 0.859 | 0.906 | 0.902 | 0.904 |

---

## Repository layout

```
run_best_models.py          one command -> metrics + figures
src/forecast.py             pure-numpy inference for the exported tree ensembles
models/best/                the four selected models (Tmax T=3, Tmin T=7, Humidity T=3, Rain T=30)
features/                   daily features of the 2026 test year, ready for the models
data/grib/                  the fourteen raw ERA5 GRIB files (2020-2026, low / high level)
data/reference/             observed targets of the test year + the climate-curve baseline
docs/index.html             the interactive 2026 playback (GitHub Pages)
outputs/                    results produced by run_best_models.py
```

---

## Data

Fourteen GRIB files, one per year and level, **332 MB** in total:

* `era5_YYYY_low.grib` — ten single-level fields: `10u`, `10v`, `2t`, `2d`, `100u`, `100v`,
  `avg_tprate`, `ssrd`, `strd`, `tcc`
* `era5_YYYY_high.grib` — four fields on the 750 hPa surface: `z`, `r`, `u`, `v`

The domain is a regular **12 × 12 grid at 0.25°**, 21.25°–24.00° N and 112.75°–115.50° E
(the Pearl River Delta). The record is **hourly, 2020-01-01 00:00 UTC → 2026-10-31 23:00 UTC**,
59,904 time steps.

The four grid points at the centre of the grid — 22.50° / 22.75° N, 114.00° / 114.25° E — define the
target area. Tmax, Tmin and Humidity are the arithmetic mean of the four points; rain is 1 when any
of the four points exceeds 0.1 mm in a day.

Data source: **ERA5** reanalysis, Copernicus Climate Data Store —
<https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=overview>

---

## Models

Four LightGBM-style gradient-boosted tree ensembles, one per target, each trained on a rolling
window of the previous *T* days:

| target | window | trees | features |
|---|---|---|---|
| Tmax | T = 3 days | 340 | 320 |
| Tmin | T = 7 days | 320 | 740 |
| Humidity | T = 3 days | 380 | 320 |
| Rain | T = 30 days | 90 | 3,155 |

The pickles hold plain numpy arrays, so reloading them needs nothing but numpy:

```python
from src.forecast import GBDT
m = GBDT("models/best/LightGBM_Tmax_T3.pkl")
y_hat = m.predict(X)          # X: (n_days, len(m.features)) float32
```

Splits: train 2020–2024 (1,827 days), validation 2025 (365 days), test 2026 (304 days). The test
year was touched once, after every hyper-parameter and window choice had been frozen on 2025.

---

## Deploy your own copy of the demo

1. Push the repository to GitHub (see `PUSH_GUIDE.md` in the parent folder if you need commands).
2. **Settings → Pages → Build and deployment → Source: Deploy from a branch → Branch: `main`,
   folder `/docs` → Save.**
3. After a minute the demo is at `https://<your-username>.github.io/<repo>/`.

---

## Limitations

* The target is a four-point areal aggregate; the model does not produce a spatial field.
* Everything is aggregated on UTC days, whereas local time is UTC + 8.
* Rain is labelled "any of four points above 0.1 mm", which lifts the rain rate to 72 %.
* Errors concentrate on days with abrupt changes: with a squared loss the model regresses to the
  conditional mean and cannot commit to a cold-front drop it has rarely seen.

---

## 中文快速开始

```bash
git clone https://github.com/YOUR-USERNAME/era5-rolling-window-forecast.git
cd era5-rolling-window-forecast
pip install -r requirements.txt
python run_best_models.py
```

脚本会打印 2026 年测试期的四项指标，并在 `outputs/` 下生成四张图。模型是纯 numpy 的树结构，
不需要 GPU、不需要安装 LightGBM、也不需要解码 GRIB。

数据为 2020–2026 年 ERA5 逐小时再分析资料，覆盖北纬 21.25°–24.00°、东经 112.75°–115.50° 的
12×12 网格（0.25°），预测对象是网格中心 2×2 四点：Tmax、Tmin、日平均相对湿度、是否降雨。

---

## License

MIT — see [LICENSE](LICENSE).
