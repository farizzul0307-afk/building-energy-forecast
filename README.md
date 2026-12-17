# Building energy forecast

Multi-task building energy load forecasting on **synthetic** hourly data, with an interactive browser demo. Built as an Information Systems (Intelligent Systems Engineering) portfolio project, related to building energy load forecasting with multi-task deep learning.

> **All data is synthetic.** It comes from a simulator (`src/energyfc/generate.py`). Nothing here describes a real building, and nothing here reports results from any thesis or employer.

## What it does

1. **Simulates** 8 buildings (office, retail, school, laboratory) for 730 days of hourly data in a hot-humid climate: weather, occupancy, and three end-use loads (cooling, lighting, plug).
2. **Forecasts** each load 1 and 24 hours ahead with five models: seasonal naive, ridge, gradient boosting, one small neural network per load, and one **multi-task** neural network predicting all three loads together.
3. **Evaluates** with a rolling-origin backtest (3 folds of 30 days). Training rows use only target times before each fold. Weather inputs are noisy forecasts, not actuals. Loads are divided by floor area so one model serves all buildings.
4. **Reports** CV(RMSE), NMBE and WAPE, by model and by building type.
5. **Explorer** (`docs/index.html`): a web page that simulates a building and trains a ridge forecaster in your browser, then flags hours where the actual load departs from the forecast (fault detection from forecast residuals).

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                                   # about 1 minute
PYTHONPATH=src python -m energyfc run --out outputs   # about 3 minutes on 2 CPUs
```

Open `docs/index.html` in a browser for the explorer, or enable GitHub Pages for the `/docs` folder.

## Results (seed 7, 24-hour-ahead, CV(RMSE) %, lower is better)

| model | cooling | lighting | plug |
| --- | --- | --- | --- |
| seasonal naive | 55.2 | 45.3 | 33.1 |
| ridge | 36.4 | 27.6 | 21.0 |
| gradient boosting | **22.9** | **16.2** | **13.6** |
| MLP, one per load | 23.9 | 18.5 | 15.5 |
| MLP, multi-task | 23.5 | 18.5 | 16.0 |

One hour ahead, gradient boosting scores 10.9 / 8.0 / 7.3.

## Honest limitations

- **Multi-task did not clearly help.** The shared network matched the separate networks within noise: slightly better on cooling at 24 hours, slightly worse on plug load. Gradient boosting beat every network.
- **Synthetic data.** The simulator is simple and the models see its exact drivers, so real buildings would be harder. Occupancy noise sets an error floor of roughly 10 percent.
- **The weather forecast is simulated** as the actual weather plus smooth noise.
- **The networks are small scikit-learn MLPs** trained on every third hour. A deep learning framework and tuning would be needed for a fair deep learning comparison.
- **The browser model is a plain ridge regression** on a simplified simulator, so its numbers are not comparable with the table above.
- Seasonal naive uses the same hour one week earlier at both horizons, so its error does not change with the horizon.

## Layout

```
src/energyfc/   config, generate, features, models, evaluate, report, pipeline, cli
tests/          pytest suite (simulator, leakage, metrics, backtest, CLI)
docs/           browser explorer (index.html)
```

MIT licence.
