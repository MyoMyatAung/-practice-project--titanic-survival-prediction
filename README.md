# Titanic Survival Prediction

Practice project exploring the [Kaggle Titanic dataset](https://www.kaggle.com/c/titanic/data) and
building a baseline survival-prediction model with scikit-learn.

## Project structure

```
.
├── titanic_survival_prediction.ipynb   # Main notebook: EDA + baseline model
├── requirements.txt                    # Python dependencies
├── data/                                # Dataset (git-ignored, see below)
└── README.md
```

## Tech stack

- numpy / pandas — data wrangling
- matplotlib / seaborn — visualization
- scikit-learn — preprocessing, model training, evaluation

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

This also installs `jupyter` and `ipykernel`, and registers a kernel named
**"Python (titanic-survival-prediction)"** for the notebook to use.

## Data

Download `train.csv` (and optionally `test.csv`) from the
[Kaggle Titanic competition](https://www.kaggle.com/c/titanic/data) and place them in a `data/` folder
at the project root. This folder is git-ignored, so the raw data is never committed.

## Run

```bash
source .venv/bin/activate
jupyter notebook titanic_survival_prediction.ipynb
```

Select the **"Python (titanic-survival-prediction)"** kernel if it isn't picked up automatically.

## Notebook contents

1. **Imports & setup** — load core libraries, set the plotting theme.
2. **Load data** — read `data/train.csv` into a DataFrame.
3. **Explore** — summary stats and a survival-by-sex plot.
4. **Baseline model** — a `LogisticRegression` pipeline (scaling for numeric features,
   one-hot encoding for categorical features) trained on an 80/20 split, with accuracy
   and a classification report on the held-out set.

## Next steps

- Feature engineering (titles from names, family size, cabin deck, fare bins)
- Handle missing `Age`/`Embarked` values more carefully
- Try other models (random forest, gradient boosting) and compare via cross-validation
- Hyperparameter tuning with `GridSearchCV`
