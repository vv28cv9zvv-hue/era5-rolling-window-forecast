#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run the four selected models on the 2026 test year and rebuild the result figures.

    python run_best_models.py

Outputs (written to ./outputs):
    metrics.csv          one row per target with all scores and the two baselines
    fig1_predictions.png predicted vs observed scatter
    fig2_series.png      observed and predicted daily series
    fig3_roc.png         ROC curve for rain
    fig4_scores.png      model versus baselines
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.forecast import GBDT

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- configuration
CONFIGS = {
    "Tmax": dict(model="models/best/LightGBM_Tmax_T3.pkl",
                 features="features/test_features_T3.parquet",
                 persistence="t2m_max_c4_lag1", unit="°C", label="LightGBM, T = 3"),
    "Tmin": dict(model="models/best/LightGBM_Tmin_T7.pkl",
                 features="features/test_features_T7.parquet",
                 persistence="t2m_min_c4_lag1", unit="°C", label="LightGBM, T = 7"),
    "Humidity": dict(model="models/best/LightGBM_Humidity_T3.pkl",
                     features="features/test_features_T3.parquet",
                     persistence="rh2m_mean_c4_lag1", unit="%", label="LightGBM, T = 3"),
    "Rain": dict(model="models/best/LightGBM_Rain_T30.pkl",
                 features="features/test_features_T30.parquet",
                 persistence=None, unit="0/1", label="LightGBM, T = 30"),
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})
INK, RED, BLUE, GREY, ORANGE = "#22303c", "#b3352b", "#2a6f9e", "#7f8c8d", "#d98a26"


# ---------------------------------------------------------------- metrics
def reg_metrics(y, p):
    err = p - y
    denom = np.maximum(np.abs(y), 0.1)
    return dict(MAE=float(np.mean(np.abs(err))),
                RMSE=float(np.sqrt(np.mean(err ** 2))),
                MAPE=float(np.mean(np.abs(err) / denom) * 100),
                R2=float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)))


def clf_metrics(y, score):
    pred = (score >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    return dict(ROC_AUC=float(roc_auc_score(y, score)),
                accuracy=float((tp + tn) / len(y)),
                precision=float(prec), recall=float(rec),
                F1=float(2 * prec * rec / max(1e-12, prec + rec)))


def main():
    ref = pd.read_csv(os.path.join(HERE, "data", "reference", "test_reference.csv"))
    climate = pd.read_csv(os.path.join(HERE, "data", "reference", "climate_curve.csv"))
    doy = pd.to_datetime(ref["date"]).dt.dayofyear
    clim = climate.set_index("doy").reindex(doy).reset_index(drop=True)

    rows, series, scores = [], {}, {}
    for task, cfg in CONFIGS.items():
        model = GBDT(os.path.join(HERE, cfg["model"]))
        feats = pd.read_parquet(os.path.join(HERE, cfg["features"]))
        X = feats[model.features].to_numpy(dtype=np.float32)
        y = ref[task].to_numpy(dtype=float)

        if task == "Rain":
            prob = model.predict_proba(X)[:, 1]
            m = clf_metrics(y.astype(int), prob)
            pers = ref["Rain_lag1"].to_numpy(dtype=float)
            clim_s = clim["Rain"].to_numpy(dtype=float)
            row = dict(target=task, configuration=cfg["label"],
                       ROC_AUC=m["ROC_AUC"], accuracy=m["accuracy"],
                       precision=m["precision"], recall=m["recall"], F1=m["F1"],
                       persistence_ROC_AUC=float(roc_auc_score(y.astype(int), pers)),
                       climate_ROC_AUC=float(roc_auc_score(y.astype(int), clim_s)),
                       n=int(len(y)), positives=int(y.sum()))
            scores[task] = dict(y=y.astype(int), pred=prob, pers=pers, clim=clim_s)
        else:
            pred = model.predict(X)
            m = reg_metrics(y, pred)
            pers = feats[cfg["persistence"]].to_numpy(dtype=float)
            mp, mc = reg_metrics(y, pers), reg_metrics(y, clim[task].to_numpy(dtype=float))
            row = dict(target=task, configuration=cfg["label"],
                       **m, persistence_RMSE=mp["RMSE"], climate_RMSE=mc["RMSE"],
                       n=int(len(y)))
            series[task] = dict(y=y, pred=pred, pers=pers, clim=clim[task].to_numpy(dtype=float))
        rows.append(row)

    met = pd.DataFrame(rows)
    met.to_csv(os.path.join(OUT, "metrics.csv"), index=False)

    # ---------------------------------------------------------------- print
    print("\n=== 2026 test year ===================================================")
    for _, r in met.iterrows():
        if r["target"] == "Rain":
            print(f"{r['target']:<9} {r['configuration']:<16} "
                  f"AUC {r['ROC_AUC']:.3f}  acc {r['accuracy']:.3f}  F1 {r['F1']:.3f}  "
                  f"(persistence {r['persistence_ROC_AUC']:.3f}, climate {r['climate_ROC_AUC']:.3f})")
        else:
            print(f"{r['target']:<9} {r['configuration']:<16} "
                  f"MAE {r['MAE']:.3f}  RMSE {r['RMSE']:.3f}  R2 {r['R2']:.3f}  "
                  f"(persistence {r['persistence_RMSE']:.3f}, climate {r['climate_RMSE']:.3f})")
    print(f"\nmetrics -> {os.path.join('outputs', 'metrics.csv')}")

    # ---------------------------------------------------------------- figures
    dates = pd.to_datetime(ref["date"])

    # fig1: scatter
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, task in zip(axes, ["Tmax", "Tmin", "Humidity"]):
        d = series[task]
        ax.scatter(d["y"], d["pred"], s=7, alpha=0.55, color=RED, edgecolors="none")
        lo, hi = min(d["y"].min(), d["pred"].min()), max(d["y"].max(), d["pred"].max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        ax.set_xlabel(f"observed {task} ({CONFIGS[task]['unit']})")
        ax.set_ylabel("predicted")
        ax.set_title(f"{task}  ·  R² = {reg_metrics(d['y'], d['pred'])['R2']:.3f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_predictions.png"))
    plt.close(fig)

    # fig2: series
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    for ax, task in zip(axes, ["Tmax", "Tmin", "Humidity"]):
        d = series[task]
        ax.plot(dates, d["y"], lw=0.9, color=INK, label="observed")
        ax.plot(dates, d["pred"], lw=0.9, color=RED, label="predicted")
        ax.set_ylabel(f"{task} ({CONFIGS[task]['unit']})")
        ax.legend(loc="upper left", fontsize=7, frameon=True)
    axes[0].set_title("2026 test period: observed versus predicted", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_series.png"))
    plt.close(fig)

    # fig3: ROC
    r = scores["Rain"]
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for score, label, color, ls in [(r["pred"], "LightGBM (T = 30)", RED, "-"),
                                    (r["clim"], "Climate curve", GREY, "--"),
                                    (r["pers"], "Persistence", ORANGE, ":")]:
        fpr, tpr, _ = roc_curve(r["y"], score)
        ax.plot(fpr, tpr, color=color, ls=ls, lw=1.6,
                label=f"{label}  AUC = {roc_auc_score(r['y'], score):.3f}")
    ax.plot([0, 1], [0, 1], color="#b8c0c8", lw=0.8, ls=":")
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.set_title("Rain / no-rain, 2026 test period", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_roc.png"))
    plt.close(fig)

    # fig4: model vs baselines
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    tasks = ["Tmax", "Tmin", "Humidity"]
    x = np.arange(len(tasks)); w = 0.26
    axes[0].bar(x - w, [met.set_index("target").loc[t, "RMSE"] for t in tasks], w, label="model", color=RED)
    axes[0].bar(x, [met.set_index("target").loc[t, "persistence_RMSE"] for t in tasks], w, label="persistence", color=ORANGE)
    axes[0].bar(x + w, [met.set_index("target").loc[t, "climate_RMSE"] for t in tasks], w, label="climate", color=GREY)
    axes[0].set_xticks(x); axes[0].set_xticklabels(tasks)
    axes[0].set_ylabel("RMSE (lower is better)"); axes[0].legend(fontsize=8)
    axes[0].set_title("Regression targets", fontsize=9)

    labels = ["LightGBM", "climate", "persistence"]
    vals = [met.set_index("target").loc["Rain", "ROC_AUC"],
            met.set_index("target").loc["Rain", "climate_ROC_AUC"],
            met.set_index("target").loc["Rain", "persistence_ROC_AUC"]]
    axes[1].bar(labels, vals, color=[RED, GREY, ORANGE], width=0.55)
    axes[1].set_ylim(0.5, 1.0); axes[1].set_ylabel("ROC-AUC (higher is better)")
    axes[1].set_title("Rain", fontsize=9)
    for i, v in enumerate(vals):
        axes[1].text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_scores.png"))
    plt.close(fig)

    print("figures -> outputs/fig1_predictions.png ... fig4_scores.png")


if __name__ == "__main__":
    main()
