# Next-Day Minimum Temperature Forecasting with a Stacked LSTM

Two-layer stacked LSTM (PyTorch) that predicts Melbourne's next-day minimum temperature from the previous 30 days, compared with persistence, a 7-day mean and Ridge regression on two unseen test years.

**Live demo:** [Hugging Face Space](https://huggingface.co/spaces/tgfdru/dl-course-project-cnn-lstm) (second tab: pick a date, get the LSTM forecast).

## Results (test 1989-1990, 730 days; LSTM = mean ± std of 3 seeds)

| Model | RMSE (°C) | MAE (°C) | R² |
|---|---|---|---|
| **Stacked LSTM (w=30)** | **2.189 ± 0.001** | **1.725** | **0.715** |
| Ridge (30 lags) | 2.224 | 1.745 | 0.706 |
| Persistence | 2.481 | 1.953 | 0.635 |
| 7-day mean | 2.596 | 2.042 | 0.600 |

Window ablation (test RMSE): 7 d 2.220 · 14 d 2.186 · 30 d 2.189 · 60 d 2.185 · 90 d 2.191.
30-day recursive forecast (Jan 1989): RMSE 2.682 °C vs flat persistence 2.770 °C.

## Protocol
Chronological split: train 1981-1986 · validation 1987-1988 · test 1989-1990 (evaluated once). Scaling fitted on training years only. Early stopping keeps `copy.deepcopy(model.state_dict())`.

## Author
Nader Al-Shehri · [LinkedIn](https://www.linkedin.com/in/nader-alshehri-15671b298)

## Run
```bash
pip install torch pandas scikit-learn matplotlib
python run_experiments.py            # ~7 min on CPU, writes outputs/
```
Or open `LSTM_Temperature_Forecast_Colab.ipynb` in Colab (self-contained).

## Structure
```
src/data.py        loading, chronological split, scaling, windows
src/models.py      StackedLSTM
src/train.py       training loop, early stopping (deepcopy)
src/baselines.py   persistence, 7-day mean, Ridge
src/metrics.py     RMSE, MAE, R²
run_experiments.py main run, 30-day forecast, window ablation, figures
outputs/           results.json + 4 figures from the reported run
```
