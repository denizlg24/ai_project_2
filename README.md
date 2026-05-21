# Fraud Detection — Setup & Run Guide

Quick-start instructions for evaluating the project.

---

## 1. Prerequisites

- Python **3.12+**
- [`uv`](https://docs.astral.sh/uv/) (Python package manager used by this project)

### Install `uv`

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**macOS / Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Verify the installation:
```bash
uv --version
```

---

## 2. Project setup

From the project root:

```bash
uv sync
```

This creates a `.venv/` and installs every dependency declared in
`pyproject.toml` / `uv.lock`. No further setup is required.

---

## 3. Run the model

The model exposes a CLI with stages. Run the full pipeline end-to-end:

```bash
uv run python -m model.main all
```

Or run individual stages:

```bash
uv run python -m model.main eda     # exploratory plots
uv run python -m model.main prep    # clean + split + feature engineering
uv run python -m model.main train   # fit XGBoost on the labeled split
uv run python -m model.main eval    # metrics, SHAP, charts
```

Outputs:
- Trained artifact → `model/artifacts/model.joblib`
- Metrics → `model/reports/metrics/evaluation.json`
- Figures → `model/reports/figures/`

The raw dataset (`data/raw/fraud.csv`) and processed parquet splits are
already included, so `train` and `eval` can be run without redoing `prep`.

---

## 4. Run the web app

The web app loads the trained model and serves an interactive form to score
individual transactions.

Make sure the model has been trained at least once (step 3) so
`model/artifacts/model.joblib` exists.

Then start the Flask server:

```bash
uv run python web/app.py
```

Open the UI in a browser:

```
http://localhost:5001
```

Fill in the transaction fields and submit — the response shows the fraud
probability, the decision at the configured threshold, and the values of the
engineered features used by the model.
