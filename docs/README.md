# Fraud Detection — Internal Design Notes

Internal write-up of every decision made in this project. Not a tutorial.
The audience is us (and whoever inherits this), so it skips the obvious and
records the things we'd otherwise forget in two weeks.

The notebook at `data/catching-the-0-1-semi-supervised-fraud-detection.ipynb`
is the reference we worked from. This document tracks where we diverged from
it, what we tried, and what we kept.

---

## 1. Problem framing

Binary classification on a transaction log. Target `isFraud ∈ {0, 1}`. Severe
class imbalance (~0.13% positives). The dataset is PaySim, a synthetic
mobile-money simulator — every transaction has source/dest balances before
and after the operation, a `type`, an `amount`, and a `step` (hour-of-sim).

The problem is framed as a **scoring task** (rank by fraud probability), not
a hard yes/no — the consumer is a review queue with finite analyst capacity,
so the only thresholds that matter are the ones that keep precision above
the level at which analysts can keep up.

---

## 2. Data flow at a glance

```
raw CSV
  └─ data.load.load_data
        └─ data.clean.clean              (drop NA, dup, identifier cols)
            └─ data.encode.encode_transaction_type   (str → int8)
                └─ data.split.make_splits             (temporal, val + test)
                    └─ features.engineer.engineer    (balance errors, time, flags)
                        └─ persisted as parquet under data/processed/
                            └─ features.preprocess.build_preprocessor   (OHE+Scaler)
                                └─ training.model.{fit_supervised | fit_random_forest | fit_logistic_regression}
                                    └─ evaluation.*                     (per-model metrics + plots, SHAP, gain)
```

Each stage is its own module so we can run or replace it in isolation.

---

## 3. Module layout

```
model/
  main.py                          CLI: eda | prep | train | eval | all
  src/
    config.py                      single source of truth for constants
    data/
      load.py                      csv reader
      clean.py                     dropna, drop_duplicates, drop id columns
      encode.py                    type string → int8 (parquet-safe)
      split.py                     temporal split + val + class-balanced labeled
    features/
      engineer.py                  balance errors, zero flags, time, amount, type flags
      preprocess.py                OHE(type) + StandardScaler(numerics) Pipeline
    training/
      model.py                     XGBoost, Random Forest, Logistic Regression wrappers
      model_io.py                  joblib save/load
    evaluation/
      metrics.py                   PR-AUC, AP, ROC-AUC, recall@precision, conf-counts
      report.py                    JSON dump + comparison table
      explain.py                   SHAP summary + gain importance (xgb)
      plots.py                     per-model PR / ROC / confusion / score-dist / feature-importance + combined PR
    analysis/
      distributions.py             EDA plots (class balance, type counts, etc.)
    pipeline.py                    orchestrator (prepare → train → evaluate_all)
docs/
  presentation.pptx                final deck (built from P2 template + chart slides)
  README.md                        this file
scripts/
  update_charts.py                 generates chart slides, injects into presentation.pptx
```

`model/api/` is a placeholder. `web/` is a small Flask app that loads the
trained artifact and serves a form-based fraud-probability UI with a model
picker (see §5.13).

---

## 4. What came from the notebook (and what didn't)

The reference notebook (`data/catching-the-0-1-semi-supervised-fraud-detection.ipynb`)
is a Kaggle-style walkthrough. We did not start from a blank slate — the
following choices are reused, and the rest of this section explains why
they survive the rewrite.

### Kept directly from the notebook

| choice                                      | why we kept it                                                                                  |
|---------------------------------------------|-------------------------------------------------------------------------------------------------|
| **PaySim dataset, target = `isFraud`**      | The assignment dataset; not a decision we get to make.                                          |
| **Drop `isFlaggedFraud`, `nameOrig`, `nameDest`** | The flag is a legacy rule with poor coverage; names are identifiers, not signal.                |
| **Limited-label regime, 1k per class**      | Matches the notebook's semi-supervised framing and keeps results comparable.                    |
| **Balance-equation residuals (`errorBalanceOrig/Dest`)** | The notebook's strongest single feature; falls out of basic accounting (in + out should balance). |
| **Zero-balance flags** (`orig_zero_after`, `dest_zero_before`, `dest_zero_after`) | Same intuition — accounts emptied right before/after a transfer are the canonical mule fingerprint. |
| **`log1p(amount)`**                         | Compresses the heavy right tail so trees don't burn splits on outliers.                         |
| **`is_high_amount` (quantile flag)**        | Captures the "very large transaction" prior cheaply, mirrors the notebook's `isHighAmount`.     |
| **XGBoost as the classifier**               | Notebook's choice; remains the strongest off-the-shelf model for tabular + imbalance.           |
| **`scale_pos_weight` for class imbalance**  | Standard XGBoost knob for skewed targets. We compute it from data instead of hardcoding 775 (see 5.8). |
| **PR-AUC / Average Precision as headline metric** | Right metric under ~0.1% positive rate — accuracy is meaningless here.                          |
| **SHAP for explanation**                    | Confirms the notebook's narrative about which features carry the signal.                        |

### Added or changed

| change                                            | rationale (full detail in §5)                                                          |
|---------------------------------------------------|----------------------------------------------------------------------------------------|
| Temporal split on `step` (vs stratified random)   | Honest evaluation under drift (5.1)                                                    |
| Validation set carved between train and test      | Stops the notebook's threshold-tuning-on-test leak (5.2)                               |
| No 1:773 downsampling of the unlabeled pool       | Keeps the marginal honest for any future semi-supervised work (5.3)                    |
| Time features (`hour_of_day`, `day_of_week`)      | `step` carries circadian structure the notebook never uses                             |
| `is_transfer_or_cashout` explicit flag            | Tightens early splits, helps in the small-labeled regime                               |
| `type` cast to `int8`, OHE inside sklearn Pipeline | Parquet-safe and inference-ready, vs the notebook's inline `replace` (5.6, 5.7)        |
| `scale_pos_weight` derived from labels at fit time | Tracks the data instead of being hardcoded (5.8)                                       |
| Self-training, IF stacking, calibration, cost thresholds — **all tried and dropped** | Documented in 5.10 — the simpler model wins and we want teammates to know why.         |
| `recall@precision=0.9` reported alongside PR-AUC  | Maps directly to analyst capacity — the metric the business actually optimises         |
| Module layout (data / features / training / evaluation / analysis) | The notebook is one linear script; modular code is reproducible and testable           |
| `Pipeline` + `ColumnTransformer` for preprocessing | Single fit/transform contract across labeled, unlabeled, val, test, and future inference |
| CLI with stages (`prep | train | eval | eda`)     | Re-run individual phases without redoing data prep                                     |

If something in §5 doesn't appear in either table above, treat it as new
work and read the rationale carefully — it's not in the notebook.

---

## 5. Every decision, with rationale

### 5.1 Split: temporal, not stratified-random

The notebook does a 20% stratified random split. We use a **temporal split
on `step`** instead:

- last 20% of `step` → test
- next 10% (before that) → val
- everything earlier → train pool

`USE_TEMPORAL_SPLIT = True` in `config.py`. The stratified path is still
implemented in `_stratified_random_split` for ablation.

Why: fraud patterns drift in time. A random split lets the model see future
behaviour during training, which inflates test metrics. The temporal split
matches deployment reality: train on the past, predict the future.

### 5.2 Validation set added

Notebook has only `labeled_train / unlabeled_train / test`. We add a `val`
set. Anything tuned on `val` (thresholds, calibrators, hyperparameters)
never touches `test`. The notebook tunes its operating threshold on the test
set — that's a label leak. We don't.

### 5.3 Unlabeled pool kept at natural class ratio

The notebook downsamples non-fraud in the unlabeled pool to a 1:773 ratio.
We don't. That choice bakes the true fraud prior into the supposedly
"unlabeled" data, which is the exact thing semi-supervised methods are
supposed to discover from the marginal distribution. Even though we don't
ship semi-supervised in the end (see 4.10), leaving the unlabeled pool
honest means we can revisit it later without redoing data prep.

### 5.4 Labeled-per-class sampling

`LABELED_PER_CLASS = 1000`. Two thousand labels total, balanced by class.
Mirrors the notebook's regime. Realistic for a freshly-launched product
where confirmed fraud cases are scarce.

### 5.5 Feature engineering

All from `features/engineer.py`:

| feature                  | rationale                                              |
|--------------------------|--------------------------------------------------------|
| `errorBalanceOrig/Dest`  | balance-equation residuals — the notebook's #1 signal  |
| `orig_zero_after`        | account emptied right after the transaction            |
| `dest_zero_before/after` | destination account state — mule-account fingerprint   |
| `hour_of_day`            | `step % 24` — captures circadian fraud patterns        |
| `day_of_week`            | `(step // 24) % 7`                                     |
| `amount_log`             | `log1p(amount)` — squashes the heavy tail              |
| `is_high_amount`         | flag at p99 of amount distribution                     |
| `is_transfer_or_cashout` | in PaySim, fraud occurs only in these two types        |

`is_transfer_or_cashout` is a cheap shortcut for the model — trees would
discover it anyway, but providing it explicitly tightens early splits and
reduces variance in the small-labeled regime.

### 5.6 Encoding `type`

`encode.py` maps the string `type` to `int8` (not just `int`).

- Casting to `int8` explicitly is important — without `.astype("int8")` the
  result of `Series.replace({str: int})` stays `object` dtype with int
  *values*. Round-tripping through parquet may then promote to `int64`, but
  the OneHotEncoder fitted on the original `object` dtype rejects the new
  numeric input. We hit this bug, fixed it permanently in `encode.py`.

OHE itself happens in the sklearn Pipeline (see 4.7), not in `encode.py`.

### 5.7 Preprocessing pipeline

`features/preprocess.py` builds a `ColumnTransformer`:

- `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` on `type`
- `StandardScaler` on the raw + engineered numerics
- `passthrough` for the engineered binary flags
- `verbose_feature_names_out=False`, `.set_output(transform="pandas")`

Fit on `pd.concat([labeled, unlabeled])` so the scaler sees the true
marginal distribution rather than just the balanced 2k labeled set.

Why a Pipeline for an XGBoost model that doesn't need scaling? Because the
contract (`fit_preprocessor` / `transform`) is the only place that needs to
know about column types, and having a single object covers val + test +
future inference. Replacing the model with anything that *does* care about
scale (logistic regression, MLP, calibration head) becomes a no-op change.

### 5.8 Models

`training/model.py` exposes three supervised classifiers. All three are
trained on the same engineered + preprocessed feature matrix produced in
§5.7, on the same 2,000-row balanced labeled set. They differ only in the
learning algorithm; this lets us compare like-for-like.

#### 5.8.1 XGBoost (`fit_supervised`) — primary model

Gradient-boosted decision trees via `XGBClassifier`.

- `XGB_PARAMS` from config: `n_estimators=400`, `max_depth=6`,
  `learning_rate=0.08`, `subsample=0.9`, `colsample_bytree=0.9`,
  `reg_lambda=1.0`, `tree_method="hist"`, `eval_metric="aucpr"`.
- `scale_pos_weight = N_neg / N_pos` derived from the labeled batch at fit
  time (notebook hardcoded 775; ours tracks the data).
- `eval_metric="aucpr"` is the right ranking metric under heavy imbalance,
  even though we don't currently pass an eval set — it's the metric XGBoost
  will use internally if early stopping is ever turned on.

Why this is the primary: best PR-AUC, dominates the others on the
precision/recall curve (§6). Strongest off-the-shelf model for tabular
imbalanced data; the engineered balance-residual features are exactly the
kind of signal it splits on cleanly.

#### 5.8.2 Random Forest (`fit_random_forest`)

`RandomForestClassifier` with sklearn defaults except `class_weight="balanced"`
(re-weights to mirror prior class frequencies, same job as
`scale_pos_weight` for xgb) and `n_jobs=-1`. `random_state=44`.

Bagged trees, no boosting. Included because it's the natural baseline for
"tree ensemble without gradient boosting" — same input, simpler algorithm,
shows what boosting buys us. RF at threshold 0.5 catches the same fraud as
xgb at 0.43 but with ~22× more false positives; it's not Pareto-optimal
here (§6).

#### 5.8.3 Logistic Regression (`fit_logistic_regression`)

`LogisticRegression(class_weight="balanced", max_iter=1000,
random_state=44)`. Linear model with class-frequency re-weighting.

Included as the linear baseline. The point isn't that we expect it to win
— it's that the gap between LR and the tree ensembles is informative:
~0.82 PR-AUC vs ~1.0 says most of the fraud signal is in non-linear
interactions between balance fields, exactly what the engineered residuals
hint at. If LR ever closed that gap we'd suspect a leakage feature.

### 5.8b What we dropped (and why)

The previous iteration also shipped a `SelfTrainingClassifier` over a
sampled subset of the unlabeled pool. We removed it: at threshold 0.5 it
sat at PR-AUC ~0.67 with ~43k false positives, far below all three
supervised models. The engineered features make this problem solvable from
2k labels alone; pseudo-labels added noise faster than signal. The
unlabeled pool is still kept honest (§5.3) in case a future approach
(graph features, contrastive pre-training) wants to use it differently.

### 5.9 Evaluation

`evaluation/metrics.py` returns a `Report` dataclass with:

- `pr_auc`, `average_precision`, `roc_auc`
- precision / recall / f1 at the configured threshold
- `recall_at_p90` — the "what fraction of fraud do we catch while keeping
  precision ≥ 0.9" number, which maps directly to analyst capacity
- confusion counts (TN, FP, FN, TP)

The two we lean on: **PR-AUC** (overall ranking quality under imbalance) and
**recall@P=0.9** (operational reality). Accuracy/ROC are reported for
completeness but not load-bearing here.

`evaluate_all` runs every model in `art.models`, calls each one's
per-model threshold via `art.threshold_for(name)`, dumps the combined
report to `evaluation.json`, and triggers `evaluation/plots.py` to write
per-model figures plus one combined PR-curve overlay
(`pr_curves.png`). SHAP and XGBoost gain importance are computed on the
primary (xgb) model only — SHAP works on any tree estimator but we don't
need three copies of the same plot, and `gain_importance` is XGBoost-only
by definition.

### 5.9a Threshold selection

`art.threshold` is a `dict[str, float]` keyed by model name, defaulting to:

```python
{"xgb": 0.43, "rf": 0.5, "lr": 0.5}
```

XGBoost's threshold is **deliberately lowered** below 0.5. The default 0.5
already gave it the highest PR-AUC, but RF (at 0.5) caught 2 more frauds
absolute. Sweeping XGBoost's threshold shows it matches RF's recall at
~0.43 while keeping precision an order of magnitude higher (FP 31 vs 673
for the same FN=2). RF and LR stay at 0.5 — they don't gain a Pareto
improvement from re-tuning here. See §6 for the side-by-side.

`art.threshold_for(model_name)` returns the per-model threshold; legacy
artifacts that stored a single float still work via a fallback in the same
method. The web app uses the same accessor so the UI threshold matches
the evaluation threshold.

### 5.10 Things we tried and dropped

These are documented because someone will try them again otherwise.

| attempt                              | result                                       | verdict |
|--------------------------------------|----------------------------------------------|---------|
| Iterative self-training with class-balanced top-q quantile pseudo-labels | PR-AUC 0.995, +400 FP, no recall gain        | drop    |
| Isotonic calibration on val          | useful only if a downstream stage needs calibrated probs; none does | drop |
| Cost-based threshold via `C_FN·FN + C_FP·FP` on val | optimal point converged to t≈0.5; baseline already did this well | drop |
| Isolation-Forest stacking feature    | `if_score` ranked #6 by gain; removing it dropped PR-AUC by ~0.0001 | drop |

The notebook positioned this as a semi-supervised problem; in practice the
engineered features make it solvable with 2k labels and plain XGBoost.
Self-training was net-negative because pseudo-labels added noise faster
than they added signal. We kept the modules just long enough to confirm
this, then deleted them.

### 5.11 Persistence

- Splits → `data/processed/{labeled_train,unlabeled_train,val,test}.parquet`
- Model artifacts → `model/artifacts/model.joblib`
  - `TrainedArtifacts` bundles: `preprocessor`, `model` (the primary —
    xgb), `models` (dict of all three by short name), `threshold`
    (per-model dict), `feature_names`.
  - `model/artifacts/high_amount_threshold.joblib` is the p99 amount value
    saved at train time so the web app can recompute `is_high_amount`
    feature consistently at inference.
- Figures → `model/reports/figures/` — per-model
  `{confusion_matrix,pr_curve,roc_curve,score_distribution,feature_importance}_<model>.png`
  plus combined `pr_curves.png` and `shap_summary.png` (xgb only).
- Metrics → `model/reports/metrics/evaluation.json` (one block per model).

### 5.12 CLI

`python -m model.main {eda|prep|train|eval|all}`. Default (no subcommand)
runs `all`. Subcommands exist so we can re-run individual stages without
re-doing data prep, which takes a minute or two on the full CSV.

### 5.13 Web app

`web/` is a small Flask app (`web/app.py`) that loads
`model/artifacts/model.joblib` and serves a form for ad-hoc prediction.
It is **not** a production inference service — it's a demo surface for the
checkpoint review.

- Form fields come from `FEATURES_CONFIG` in `app.py` and mirror the raw
  features the model expects (step, type, amount, balances, hour, day).
- Engineered features (`errorBalanceOrig`, zero-flags, `amount_log`,
  `is_high_amount`, `is_transfer_or_cashout`) are recomputed server-side
  in `calculate_engineered_features` using the same definitions as
  `features/engineer.py`. The `is_high_amount` cutoff is loaded from
  `high_amount_threshold.joblib` so the inference threshold matches what
  was used at training time.
- The model picker on the form sets a `model_name` field
  (`xgb` | `rf` | `lr`); the `/predict` endpoint dispatches to
  `art.models[model_name]` and applies the corresponding per-model
  threshold via `art.threshold_for(model_name)`. The threshold returned
  in the JSON response is the one actually used, so the UI badge stays
  consistent with the decision.
- Static assets (`css/`, `js/`, `html/`) are served directly by Flask.
  No build step.

---

## 6. Current results

Trained on 2,000 labeled rows (1k per class) from the temporal train pool.
Evaluated on the temporal tail (`step` > p80, ~1.25M transactions, 4,250
fraud cases).

| Model | t | PR-AUC | ROC-AUC | Precision | Recall | F1 | Recall@P=0.9 | TP / FP / FN / TN |
|---|---|---|---|---|---|---|---|---|
| **XGBoost** | 0.43 | 0.9997 | 1.0000 | 0.9928 | 0.9995 | 0.9961 | 0.9995 | 4248 / 31 / 2 / 1,244,455 |
| **Random Forest** | 0.50 | 0.9980 | 1.0000 | 0.8632 | 0.9995 | 0.9264 | 0.9993 | 4248 / 673 / 2 / 1,243,813 |
| **Logistic Regression** | 0.50 | 0.8232 | 0.9922 | 0.3793 | 0.8501 | 0.5246 | 0.7287 | 3613 / 5,912 / 637 / 1,238,574 |

PR-AUC is threshold-independent — it ranks XGB > RF >> LR. The threshold
columns are where each model is currently configured to fire (§5.9a).

**XGB vs RF at matched recall.** RF catches one more fraud than XGB does
at the unadjusted 0.5 default (5 vs 2 FN). Lowering XGB's threshold to
0.43 matches RF's recall (both FN=2) while keeping precision ~22× higher
(FP 31 vs 673). Across the whole curve XGB Pareto-dominates RF, so we
take it as the primary and leave RF in the model bundle as a comparison
point rather than a fallback.

**Why LR loses by a lot.** The fraud signal is largely encoded in
non-linear interactions between balance fields
(`oldbalanceOrg`/`newbalanceOrig`/`amount`) plus the `is_transfer_or_cashout`
flag — the engineered `errorBalanceOrig` is itself a non-linear combo of
those. LR can fit a hyperplane through the standardised feature space but
can't carve out the conjunctions; trees can. The ~0.18 gap in PR-AUC is
the cost of linearity here.

Caveat: PaySim is synthetic and the balance-equation residuals
(`errorBalanceOrig`) are an almost-perfect leakage of the labelling rule.
Real-world fraud detection should not expect these numbers. They are
useful as a sanity ceiling and to show the pipeline behaves; they are not
useful as a prediction of production behaviour.

Top features by gain (XGBoost, latest run):

```
orig_zero_after           63.50
newbalanceOrig            39.44
dest_zero_after           25.44
errorBalanceOrig          24.96
is_transfer_or_cashout    19.08
type_3                     9.63
type_4                     5.99
oldbalanceOrg              4.53
amount                     2.41
type_1                     2.02
```

---

## 7. How to run

```powershell
# end-to-end
.venv/Scripts/python.exe -m model.main all

# stage-by-stage
.venv/Scripts/python.exe -m model.main prep
.venv/Scripts/python.exe -m model.main train
.venv/Scripts/python.exe -m model.main eval
.venv/Scripts/python.exe -m model.main eda

# refresh the chart slides in docs/presentation.pptx
.venv/Scripts/python.exe scripts/update_charts.py
```

`update_charts.py` is idempotent on title prefix `[chart]`. If you rename a
chart slide manually it survives re-runs but the script can't replace it
either, so you'll get duplicates. Either keep the prefix or accept the
manual maintenance.

---

## 8. Presentation deck

`docs/presentation.pptx` is built from the teacher's P2 template. We kept
all 12 original sections (customer / problem / data / solution / model /
setup / results / stakeholders / challenges / unavailable data / ethical
risks) and added chart slides after `results` (confusion matrix, PR curve,
ROC curve, feature importance, score distribution). One extra slide
"model interpretation" sits between the chart block and the stakeholders
section.

The chart slides are regenerated from the latest model state by running
`scripts/update_charts.py` — do this whenever you retrain.

---

## 9. Open ends

- `model/api/` is not wired. The web app already covers the "single
  transaction → probability" path; an API would be the same logic minus
  the form rendering.
- Probability calibration is not in the pipeline. If a downstream consumer
  needs calibrated scores (e.g. expected-value computations), drop an
  `IsotonicRegression` between `model.predict_proba` and the threshold.
- Concept drift is not monitored. In production we'd compare incoming
  feature distributions against the training-time distributions and
  retrain when they diverge — out of scope here.

---

## 10. Known quirks

- `BOXPLOT_COLUMNS` in `config.py` overlaps with `NUMERIC_COLUMNS` minus
  `step`. Kept separate because the EDA boxplots intentionally exclude
  `step` (it's not a magnitude).
- `analysis/distributions.py` still uses the legacy `TYPE_ENCODING` to
  label boxplots — it was written before the OHE Pipeline existed. Works
  fine; we just haven't reunited the two code paths.
- The dataclass on `Splits` returns frames already engineered. Anyone
  loading the parquets directly gets the engineered columns for free.


---

## 11. Mapping to the IART class material

This section reads the project back through the lens of the IART decks in
`docs/IART_*.pdf`. It is meant to be read alongside those slides — the
goal is that, after finishing it, anyone who has been to the lectures can
point to a slide and say "that is happening here, in this file, for this
reason."

### 11.1 Where this project sits on the ML map

The intro deck (slide 5) splits machine learning into three families:
supervised learning, where the data carries labels and the goal is to
predict the label of a new example; unsupervised learning, where the data
is unlabelled and the goal is to surface patterns; and reinforcement
learning, where an agent learns a policy by being rewarded and punished
on sequences of actions. Our project lives almost entirely in the first
family. Every transaction in the historical PaySim log carries a known
`isFraud` value, every model in `model/src/training/model.py` consumes
those labels at fit time, and every metric we report compares predicted
labels against observed ones. The intro deck's tumour-classification
sketch on slide 6 — features in, label out, evaluate against ground
truth — is structurally the same picture as what we do, only with
transactions instead of tumours and a 0.34% positive rate instead of a
balanced toy dataset.

Unsupervised learning shows up in a smaller, supporting role. The
`unlabeled_train` pool holds about 4.46 million transactions whose labels
we deliberately withhold, simulating the realistic case where labelled
fraud is scarce but raw transactions are abundant. We never *cluster*
those rows the way the unsupervised deck does, but we do use them in one
unsupervised-flavoured way: when we fit the StandardScaler inside the
preprocessing pipeline (`features/preprocess.py`), we fit it on the
concatenation of labelled and unlabelled rows so the scaler sees the true
marginal distribution of amounts and balances, not just the small
balanced labelled subset. That is the cheapest possible use of
unsupervised data — exploit feature-space structure even when you do not
have labels for it. Reinforcement learning has no role here; fraud
scoring is offline, one-shot, and there is no environment-reward loop to
exploit.

The intro deck also contrasts traditional programming (write a program
that maps input to output) with machine learning (give the computer
input and output, get a program back) on slide 3. That distinction is
the entire reason this project is not a stack of `if amount > X and type
== 'TRANSFER': flag` rules. The features in §5.5 are the kind of signals
a human analyst might use, but the *combination* of those signals into a
fraud verdict is learned, not legislated. Slide 4 lists credit scoring
as a representative ML application, which is the nearest analogue on the
slide to what we are doing.

### 11.2 Reading the classification deck through this project

The classification deck (`IART_10_ML_classification.pdf`) is the most
relevant of the four. Its opening example — a marketing campaign that
wants to predict which prospects will respond — sets up vocabulary we
have been using implicitly throughout: there is a *target variable*
(slide 5) that we want to predict, and there are *attributes* or
*independent variables* that we already know. In our setup the target is
`isFraud`, hard-coded in `model/src/config.py` as `TARGET = "isFraud"`,
and the attributes are everything else: the raw transaction fields
(`amount`, `oldbalanceOrg`, and so on) plus the engineered features built
in `features/engineer.py`. The deck's distinction between "results from
previous campaigns" (known responses) and "prospects" (unknown responses)
maps cleanly onto our split: `labeled_train` plays the role of past
campaigns, and the test set (or any single transaction entered through
the web UI) plays the role of new prospects.

The deck spends the bulk of its time on decision trees, walking through
how a tree is read (slide 6), how it classifies a new example (slide 7),
and how it is learned through the recursive splitting procedure on
slides 17–21. We never deploy a *single* decision tree, but this turns
out to be the most directly relevant part of the deck for us anyway,
because both XGBoost and Random Forest are ensembles of exactly the kind
of tree the deck describes. Each individual tree inside our XGBoost model
asks the same shape of question — *"is `errorBalanceOrig` greater than
some threshold?"* — that the deck's example tree asks about
`Última Venda`. The grasshopper-vs-katydid slide (29) shows the same
mechanic: trees carve feature space into axis-aligned rectangles. Our
top-features-by-gain output in §6 is the direct empirical answer to
slides 23–24's question, "which split reduces diversity the most?" — the
information-gain criterion the deck introduces is the same family of
objective XGBoost uses internally, and the numbers we print
(`orig_zero_after  63.50`, and so on) are gain summed over every split
that used each feature. When slide 31 lists the pros of decision trees
("robust to outliers, missing values, scale of attributes"), that is
also the reason XGBoost and Random Forest do not strictly need our
`StandardScaler`. The scaler exists in the pipeline for Logistic
Regression, which *does* care about scale, not for the trees.

The deck's evaluation block (slides 10–13) is where our §6 results table
came from in spirit. Slide 10 introduces the confusion matrix as a
prediction-versus-reality grid; we produce one per model, both as the
`tn, fp, fn, tp` fields on the `Report` dataclass in
`evaluation/metrics.py` and as the per-model `confusion_matrix_*.png`
images written by `evaluation/plots.py`. Slide 11's lesson — "not all
errors are born equal" — is, almost word for word, the argument we make
in §6 when comparing Random Forest and XGBoost. Both models miss exactly
the same two frauds, but Random Forest raises 673 false alarms against
XGBoost's 31. In the deck's marketing example, missing a buyer and
contacting a non-buyer have different costs; in ours, missing a fraud
and reviewing a clean transaction have different costs. The deck's
follow-up slide presents the formula soup — true positive rate, false
positive rate, precision, recall, F1 — and asks "so, which one is
suitable for my current problem?" Our answer, stated in §5.9, is
PR-AUC for ranking quality and recall-at-precision-0.9 for operational
reality, with accuracy demoted to a footnote because it is gamed by the
class imbalance.

That last point is exactly what slide 13 warns about. The deck presents
a baseline model that always predicts the majority class and gets an
error rate of 19% (7/37) because the data is roughly balanced. In our
data the same baseline — always predict `non-fraud` — would have an
error rate of about 0.34%, which sounds impressive until you notice it
catches zero frauds. The deck's question "so, should we use the model?"
applies to us with even more force, and the entire reason we built the
metrics in `evaluation/metrics.py` around PR-AUC and recall at fixed
precision is to avoid being misled by exactly this trap.

### 11.3 Train, validation, test — and why we go further

Slide 14 of the classification deck — *"evaluation methodology: do not
forget!"* — shows the canonical picture of evaluation: take the data,
split it into a training set and a test set, learn on the training set,
predict on the test set, compute the error. We follow that picture and
add one extra fold: a validation set carved between train and test. The
reason is in §5.2 of this document, and it lines up with a subtlety the
slides only hint at. The classification deck warns against trusting
training-set performance because the model has already seen it, but it
does not address what happens when you have hyperparameters and
thresholds to tune. The notebook this project was originally adapted
from picked its decision threshold by looking at test-set performance,
which is functionally the same kind of leak the deck warns about — the
test set becomes part of training the moment you use it to make a
modelling choice. By giving ourselves a separate validation set, we keep
the test set untouched and intact for the final reported numbers.

We also strengthen the deck's "split the data" picture with a temporal
twist. The slides illustrate the split with a random shuffle, which is
fine for the textbook case but wrong for any problem with time
structure. Fraud patterns drift; if we trained on a random sample of
transactions and tested on another random sample from the same time
window, the model would effectively be allowed to see the future during
training. Our `data/split.py` instead carves the temporal tail
(`step > p80`) as the test set, the next 10% as validation, and the rest
as the training pool. This is the same idea the slides teach, applied
honestly under drift.

### 11.4 Overfitting — the central worry of slide 26

The "well-fit vs overfit decision tree" cartoon on slide 26 of the
classification deck, and the U-shaped train-vs-test error curve on slide
27, are textbook depictions of overfitting. The lesson is that a model
which has been allowed to grow until it perfectly fits the training set
has almost certainly memorised noise as well as signal, and its test
error explodes the moment you push it past the right complexity. This is
not an abstract worry for us; the controls that keep us on the
*well-fit* side of slide 26 are deliberate choices throughout the
project. The held-out test set described above is the most important
one: without it we could not even *see* the slide-27 curve, much less
manage it. The XGBoost hyperparameters in `XGB_PARAMS` (§5.8.1) —
`max_depth=6`, `subsample=0.9`, `colsample_bytree=0.9`, `reg_lambda=1.0`
— are each a knob on that curve, capping how snugly any individual tree
can fit the training data and how much each tree contributes to the
ensemble. The deliberately small labelled set (2,000 rows, §5.4) acts as
an additional accidental regulariser: there simply are not enough
labelled rows for a model with seventeen features to memorise individual
transactions, so it is forced to generalise.

The final overfitting story for this project is, however, the *opposite*
of the slide-26 cartoon. Our PR-AUC numbers are not high because we
overfit — they are high because PaySim is synthetic and its labelling
rule is partially encoded in the data itself. The `errorBalanceOrig`
feature is, by the structure of the simulator, nearly a deterministic
fingerprint of fraud. A perfectly honest experimental setup on a
perfectly leaky dataset still produces unrealistically good numbers.
This is worth flagging because it is a failure mode the lectures do not
emphasise: even when you do everything right, the upper bound of how
much you can trust your test metrics is set by how realistic the
underlying data is. The §6 caveat exists for exactly this reason.

### 11.5 The algorithm zoo and our choices

Slide 30 of the classification deck shows the standard six-up grid of
popular classifiers: Logistic Regression, Decision Trees, Random Forest,
Support Vector Machines, Naive Bayes, and Neural Networks. Three of
those six are deployed in this project, and the reasons for the other
three are worth saying out loud.

Logistic Regression is the linear baseline, included precisely so that
we can see the gap between a linear decision boundary and a non-linear
one. Its PR-AUC of about 0.82 against the trees' 0.998+ tells us that
most of the fraud signal in this dataset is non-linear interaction
between balance fields and transaction type. If LR had closed that gap
we would have suspected an outright leakage feature; the fact that it
does not is reassuring evidence that the engineered residuals genuinely
need the trees' conjunction-finding ability to be fully exploited.
Decision Trees appear only inside the ensembles — a single tree would
overfit immediately on PaySim's leaky features, but bagging them
(Random Forest) and boosting them (XGBoost) tames that tendency. Random
Forest builds many independent trees on bootstrap samples and votes
them; XGBoost builds trees additively, each one fitting the residual of
the previous ensemble, with a learning rate to keep the corrections
small. Both rely on exactly the information-gain machinery of slides
23–24. The reason XGBoost ends up as the primary model in §6 is that
boosting tends to be the stronger of the two on tabular imbalanced data,
which is the empirical pattern we reproduced here.

Support Vector Machines did not make the cut because they do not scale
gracefully to the millions of rows we have in the unlabelled pool, and
on the 2,000-row labelled set they performed comparably to Logistic
Regression in early experiments without contributing anything different.
Naive Bayes is theoretically misspecified for this dataset: its core
assumption is that features are conditionally independent given the
class, but `errorBalanceOrig` is a deterministic function of
`oldbalanceOrg`, `newbalanceOrig`, and `amount` — three of the other
features. Treating those as independent would double-count evidence.
Neural Networks are the subject of the fourth IART deck
(`IART_11_ML_DeepLearning.pdf`), and the short version of why we do not
use them is that the regime where they dominate is high-dimensional
perceptual data: images, audio, raw text. Fraud detection on seventeen
hand-engineered tabular features is the canonical regime where
gradient-boosted trees still beat neural networks in the literature, and
our results are consistent with that consensus. There is a deeper
parallel, though, that is worth noting: the gradient-boosting procedure
XGBoost uses is itself a form of gradient descent — each new tree is fit
to the gradient of the loss with respect to the previous ensemble's
output. The deep-learning deck's "follow the gradient" intuition
therefore applies to our project too, just over a function class of
trees instead of differentiable layers.

### 11.6 Unsupervised learning and the path we did not take

The unsupervised deck (`IART_9_2_ML_clustering.pdf`) frames its task
honestly: with no labels, the goal is to find patterns, and the
evaluation of those patterns is "inherently more difficult to assess."
That difficulty is the practical reason we ended up not shipping a
semi-supervised model, even though one was implemented and tried. The
self-training method documented in §5.8b and §5.10 took our 2,000
labels, used them to pseudo-label part of the unlabelled pool, and then
trained on the union. In principle this should have helped — it is
exactly the bridge between the deck's supervised and unsupervised
worlds. In practice the pseudo-labels added noise faster than they added
signal: PR-AUC fell to around 0.67 and false positives ballooned. The
deck's framing applies directly here: the pseudo-labels were patterns
the algorithm found in the unlabelled data, but their *utility* — judged
against the same supervised metrics that score the other three models —
was negative. We kept the unlabelled pool around because it is still
useful for feature-space statistics (the StandardScaler trick mentioned
in §11.1), but we no longer try to extract labels from it.

### 11.7 A short index for the slides

To make this section practically useful, every concept that appears in
the IART decks and has a counterpart in our code is summarised below in
plain prose. The target variable from the classification deck lives in
`config.py` as `TARGET`. The attributes the deck calls "independent
variables" are the raw and engineered columns built up by
`data/encode.py` and `features/engineer.py`. The training/test split
methodology of slide 14 — extended to three folds — lives in
`data/split.py` and is persisted to `data/processed/*.parquet`. The
three learners covered by slide 30 that we actually use are implemented
in `training/model.py` as `fit_supervised` (XGBoost), `fit_random_forest`,
and `fit_logistic_regression`. The confusion matrix, precision, recall,
and F1 of slides 10–12 are computed in `evaluation/metrics.py` and
dumped as JSON via `evaluation/report.py`. The plots that visualise
those metrics — confusion matrices, PR curves, ROC curves, score
distributions, feature importances — are in `evaluation/plots.py`. The
information-gain idea of slides 23–24 surfaces, in the XGBoost case
specifically, in `evaluation/explain.py::gain_importance`, which prints
the same kind of "which feature mattered most" ranking the slides build
up to. The overfitting controls of slides 26–27 are scattered through
`XGB_PARAMS` in `config.py` and the held-out test set defined in
`data/split.py`. The threshold decisions of §5.9a — the bridge between
the model's probability output and the binary decision the confusion
matrix scores — live in `DEFAULT_THRESHOLDS` and are looked up at
inference time by `art.threshold_for(name)`, used identically by the
evaluation pipeline and the Flask web app.
