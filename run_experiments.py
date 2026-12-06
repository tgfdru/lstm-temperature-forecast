"""End-to-end experiment for Project 2: next-day minimum temperature with a
two-layer stacked LSTM vs. persistence, 7-day mean and Ridge baselines.

Outputs (in ./outputs):
  results.json            all metrics (val + test), per seed and aggregated
  fig_learning_curve.png  train/val MSE of the main LSTM run
  fig_test_predictions.png  actual vs LSTM on the two unseen test years
  fig_30day_forecast.png  recursive 30-day forecast vs actual (Jan 1989)
  fig_window_ablation.png test RMSE vs input window length

Usage:  python run_experiments.py [--csv path_or_url] [--quick]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.baselines import fit_ridge, mean_7day, persistence
from src.data import DATA_URL, Scaler, load_series, make_windows, split_indices
from src.metrics import report
from src.train import predict, train_lstm

OUT = Path("outputs")
SEEDS = [42, 43, 44]
MAIN_WINDOW = 30
ABLATION_WINDOWS = [7, 14, 30, 60, 90]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build(series, window):
    """Scale with train-only statistics and build windows for every split."""
    vals = series.values
    tr_i, va_i, te_i = split_indices(series, window)
    scaler = Scaler().fit(vals[tr_i])
    z = scaler.transform(vals)
    sets = {name: make_windows(z, idx, window)
            for name, idx in (("train", tr_i), ("val", va_i), ("test", te_i))}
    return sets, scaler, (tr_i, va_i, te_i)


def run_lstm(sets, scaler, seed, **kw):
    """Train one LSTM; return model, history, and val/test predictions in deg C."""
    (Xtr, ytr), (Xva, yva), (Xte, _) = sets["train"], sets["val"], sets["test"]
    model, hist = train_lstm(Xtr, ytr, Xva, yva, seed=seed, device=DEVICE, **kw)
    pv = scaler.inverse(predict(model, Xva, DEVICE))
    pt = scaler.inverse(predict(model, Xte, DEVICE))
    return model, hist, pv, pt


def agg(runs):
    """Mean and std of each metric across seeds."""
    keys = runs[0].keys()
    return {k: {"mean": float(np.mean([r[k] for r in runs])),
                "std": float(np.std([r[k] for r in runs]))} for k in keys}


def recursive_forecast(model, scaler, history_z, horizon):
    """Multi-step forecast: feed each prediction back as the newest input."""
    win = list(history_z)
    preds = []
    for _ in range(horizon):
        x = np.array(win[-len(history_z):], dtype=np.float32)[None, :]
        p = float(predict(model, x, DEVICE)[0])
        preds.append(p)
        win.append(p)
    return scaler.inverse(np.array(preds))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=DATA_URL)
    ap.add_argument("--quick", action="store_true", help="1 seed, fewer epochs")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    seeds = SEEDS[:1] if args.quick else SEEDS
    epochs = 20 if args.quick else 100
    t0 = time.time()

    s = load_series(args.csv)
    res = {"data": {"n_days": len(s), "start": str(s.index.min().date()),
                    "end": str(s.index.max().date()),
                    "split": "train 1981-1986 | val 1987-1988 | test 1989-1990"},
           "device": DEVICE, "seeds": seeds}

    # ---------------- main experiment (window = 30) ----------------
    sets, scaler, (tr_i, va_i, te_i) = build(s, MAIN_WINDOW)
    yva_c = s.values[va_i]
    yte_c = s.values[te_i]
    Xva_c = scaler.inverse(sets["val"][0])
    Xte_c = scaler.inverse(sets["test"][0])
    Xtr_c = scaler.inverse(sets["train"][0])
    res["data"].update(n_train=len(tr_i), n_val=len(va_i), n_test=len(te_i))

    # Baselines (in deg C directly)
    ridge = fit_ridge(Xtr_c, s.values[tr_i])
    base = {
        "Persistence": (persistence(Xva_c), persistence(Xte_c)),
        "7-day mean": (mean_7day(Xva_c), mean_7day(Xte_c)),
        "Ridge (30 lags)": (ridge.predict(Xva_c), ridge.predict(Xte_c)),
    }
    res["ridge_alpha"] = float(ridge.alpha_)
    res["main"] = {name: {"val": report(yva_c, pv), "test": report(yte_c, pt)}
                   for name, (pv, pt) in base.items()}

    # LSTM over several seeds
    val_runs, test_runs, models, hists, test_preds = [], [], [], [], []
    for sd in seeds:
        m, h, pv, pt = run_lstm(sets, scaler, sd, epochs=epochs)
        val_runs.append(report(yva_c, pv))
        test_runs.append(report(yte_c, pt))
        models.append(m); hists.append(h); test_preds.append(pt)
        print(f"[seed {sd}] best epoch {h['best_epoch']}  test {test_runs[-1]}")
    res["main"]["LSTM (2-layer, w=30)"] = {
        "val": agg(val_runs), "test": agg(test_runs),
        "per_seed_test": test_runs, "best_epochs": [h["best_epoch"] for h in hists]}

    # ---------------- 30-day recursive forecast (Jan 1989) ----------------
    last_hist = scaler.transform(s.values[te_i[0] - MAIN_WINDOW:te_i[0]])
    actual30 = s.values[te_i[:30]]
    rec = np.array([recursive_forecast(m, scaler, last_hist, 30) for m in models])
    one_step = np.array([p[:30] for p in test_preds])
    res["forecast_30d"] = {
        "period": f"{s.index[te_i[0]].date()} .. {s.index[te_i[29]].date()}",
        "recursive_LSTM": report(actual30, rec.mean(0)),
        "one_step_LSTM": report(actual30, one_step.mean(0)),
        "persistence_flat": report(actual30, np.full(30, s.values[te_i[0] - 1])),
    }

    # ---------------- window-length ablation ----------------
    abl = {}
    for w in ABLATION_WINDOWS:
        sets_w, sc_w, (_, _, te_w) = build(s, w)
        runs = [report(s.values[te_w], run_lstm(sets_w, sc_w, sd, epochs=epochs)[3])
                for sd in seeds]
        abl[w] = agg(runs)
        print(f"[ablation w={w}] RMSE {abl[w]['RMSE']['mean']:.3f} ± {abl[w]['RMSE']['std']:.3f}")
    res["ablation"] = abl
    res["runtime_sec"] = round(time.time() - t0, 1)
    (OUT / "results.json").write_text(json.dumps(res, indent=2))

    # ---------------- figures ----------------
    h = hists[0]
    plt.figure(figsize=(7, 4))
    plt.plot(h["train"], label="train MSE (scaled)")
    plt.plot(h["val"], label="val MSE (scaled)")
    plt.axvline(h["best_epoch"] - 1, ls="--", c="gray", label=f"best epoch {h['best_epoch']}")
    plt.xlabel("epoch"); plt.ylabel("MSE"); plt.legend(); plt.title("LSTM learning curve (seed 42)")
    plt.tight_layout(); plt.savefig(OUT / "fig_learning_curve.png", dpi=150); plt.close()

    dates = s.index[te_i]
    plt.figure(figsize=(11, 4))
    plt.plot(dates, yte_c, lw=0.8, label="actual")
    plt.plot(dates, np.mean(test_preds, 0), lw=0.8, label="LSTM (seed mean)")
    plt.ylabel("min temp (°C)"); plt.legend(); plt.title("Test period 1989-1990: one-step-ahead")
    plt.tight_layout(); plt.savefig(OUT / "fig_test_predictions.png", dpi=150); plt.close()

    d30 = s.index[te_i[:30]]
    plt.figure(figsize=(9, 4))
    plt.plot(d30, actual30, "o-", ms=3, label="actual")
    plt.plot(d30, rec.mean(0), "s-", ms=3, label="LSTM recursive 30-day")
    plt.plot(d30, one_step.mean(0), "^-", ms=3, label="LSTM one-step")
    plt.ylabel("min temp (°C)"); plt.legend(); plt.title("30-day forecast, January 1989")
    plt.xticks(rotation=30); plt.tight_layout()
    plt.savefig(OUT / "fig_30day_forecast.png", dpi=150); plt.close()

    ws = list(abl)
    plt.figure(figsize=(6, 4))
    plt.errorbar(ws, [abl[w]["RMSE"]["mean"] for w in ws],
                 yerr=[abl[w]["RMSE"]["std"] for w in ws], marker="o", capsize=4)
    plt.axhline(res["main"]["Persistence"]["test"]["RMSE"], ls="--", c="gray", label="persistence")
    plt.xlabel("input window (days)"); plt.ylabel("test RMSE (°C)"); plt.legend()
    plt.title("Window-length ablation"); plt.tight_layout()
    plt.savefig(OUT / "fig_window_ablation.png", dpi=150); plt.close()
    print(f"done in {res['runtime_sec']} s")


if __name__ == "__main__":
    main()
