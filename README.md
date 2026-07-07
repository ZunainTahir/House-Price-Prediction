# House Price Prediction

A regression pipeline that predicts house sale prices using the Ames Housing dataset (Kaggle's House Prices - Advanced Regression Techniques competition). Covers the full ML workflow: data cleaning, feature engineering, preprocessing pipelines, model comparison, and evaluation.

## Overview

This project predicts `SalePrice` for houses in Ames, Iowa based on 79 explanatory features (square footage, quality ratings, neighborhood, year built, etc). The target is log-transformed during training to handle its right-skewed distribution, then converted back to dollars for the final predictions.

## Dataset

- Source: [Kaggle - House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
- 1460 training rows, 1459 test rows, 79 features
- Not included in this repo (see `.gitignore`) — download `train.csv`/`test.csv` from Kaggle and place them in `data/raw/`

## Approach

**Data cleaning**
- Missing values handled based on *why* they're missing: features like `PoolQC`/`GarageType` are filled with `"None"` (the house simply lacks that feature), while `LotFrontage` is imputed using the median per neighborhood
- Removed two known outliers (very large homes with abnormally low sale prices)

**Feature engineering**
- `TotalSF`: combined basement + 1st floor + 2nd floor square footage
- `HouseAge`, `YearsSinceRemodel`: derived from year columns relative to sale year
- `TotalBath`: consolidated full/half bathrooms (above and below ground) into one metric

**Preprocessing pipeline** (`src/data_preprocessing.py`)
- Numeric features: median imputation + standard scaling
- Nominal categorical features (e.g. `Neighborhood`, `MSZoning`): one-hot encoded
- Ordinal quality ratings (e.g. `ExterQual`, `KitchenQual`): ordinal-encoded preserving their natural rank (Po < Fa < TA < Gd < Ex)

**Modeling** (`src/train.py`)
Compared five models using 5-fold cross-validation: Linear Regression, Ridge, Lasso, Random Forest, and Gradient Boosting. Selected the best performer based on cross-validated RMSE.

| Model | Validation RMSE | R2 |
|---|---|---|
| Ridge (best) | 0.1166 | 0.906 |
| Lasso | 0.1122 | 0.913 |
| Gradient Boosting | 0.1195 | 0.901 |
| Linear Regression | 0.1218 | 0.897 |
| Random Forest | 0.1322 | 0.879 |

*(RMSE reported on log-transformed SalePrice)*

## Project Structure
done
NExt
Remeber the code must look like human written not aiOrchestrated human-like training script with authentic code stylingOrchestrated human-like training script with authentic code stylingGood — noted, I'll keep the code clean and practical, not over-commented or robotic. Here's src/train.py:Created 2 filesCreated 2 filesCopy this into your src/train.py:
pythonimport pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

from data_preprocessing import load_processed_data, get_feature_lists, build_preprocessor


TRAIN_PATH = '../data/processed/train_cleaned.csv'
TEST_PATH = '../data/processed/test_cleaned.csv'
MODEL_SAVE_PATH = '../models/house_price_model.pkl'


def main():
    train, test = load_processed_data(TRAIN_PATH, TEST_PATH)

    numeric_cols, nominal_cols, ordinal_cols = get_feature_lists(train)
    feature_cols = numeric_cols + nominal_cols + ordinal_cols

    X = train[feature_cols]
    y = train['SalePrice_log']

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = build_preprocessor(numeric_cols, nominal_cols, ordinal_cols)

    models = {
        'Linear Regression': LinearRegression(),
        'Ridge': Ridge(alpha=10),
        'Lasso': Lasso(alpha=0.001),
        'Random Forest': RandomForestRegressor(n_estimators=300, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(random_state=42)
    }

    results = {}

    for name, model in models.items():
        pipe = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('model', model)
        ])

        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_val)

        rmse = np.sqrt(mean_squared_error(y_val, preds))
        mae = mean_absolute_error(y_val, preds)
        r2 = r2_score(y_val, preds)

        cv_scores = cross_val_score(pipe, X_train, y_train, cv=5,
                                     scoring='neg_root_mean_squared_error')
        cv_rmse = -cv_scores.mean()

        results[name] = {
            'pipeline': pipe,
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'cv_rmse': cv_rmse
        }

        print(f'{name}')
        print(f'  Validation RMSE: {rmse:.4f}')
        print(f'  Validation MAE:  {mae:.4f}')
        print(f'  R2 Score:        {r2:.4f}')
        print(f'  CV RMSE (5-fold): {cv_rmse:.4f}')
        print()

    best_name = min(results, key=lambda k: results[k]['cv_rmse'])
    best_pipeline = results[best_name]['pipeline']

    print(f'Best model: {best_name} (CV RMSE: {results[best_name]["cv_rmse"]:.4f})')

    joblib.dump(best_pipeline, MODEL_SAVE_PATH)
    print(f'Saved best model to {MODEL_SAVE_PATH}')


if __name__ == '__main__':
    main()
What this does, briefly:

Loads your cleaned CSVs, splits features into the 3 buckets from data_preprocessing.py
Does an 80/20 train/validation split
Trains 5 different models (simple → complex): Linear, Ridge, Lasso, Random Forest, Gradient Boosting — each wrapped with the preprocessor in one Pipeline, so encoding happens correctly every time
Evaluates each on RMSE, MAE, R², plus 5-fold cross-validation (more reliable than a single split)
Picks whichever model has the best (lowest) cross-validated RMSE, and saves that full pipeline (preprocessing + model together) to models/house_price_model.pkl

To run it, in your terminal (with venv active):
powershellcd src
python train.py
Note: we cd src first because the file's paths (../data/...) are relative to running it from inside src/.
Run it and paste the output — this will take maybe 30-90 seconds depending on your machine (Random Forest/Gradient Boosting are the slow parts).rocess -ExecutionPolicy RemoteSigned) ; (& d:\Courses_Playlists\Python_Projects\house-price-prediction\venv\Scripts\Activate.ps1)           cd src
>> python train.pyes_Playlists\Python_Projects\house-price-prediction> 
Linear Regression
  Validation RMSE: 0.1218
  Validation MAE:  0.0857
  R2 Score:        0.8972
  CV RMSE (5-fold): 0.1209
Ridge
  Validation RMSE: 0.1166
  Validation MAE:  0.0848
  R2 Score:        0.9058
  CV RMSE (5-fold): 0.1120
D:\Courses_Playlists\Python_Projects\house-price-prediction\venv\Lib\site-packages\sklearn\linear_model\_coordinate_descent.py:840: ConvergenceWarning: Objective did not converge. You might want to increase the number of iterations, check the scale of the features or consider increasing regularisation. Duality gap: 2.867935e-02, tolerance: 1.503e-02
  model = cd_fast.enet_coordinate_descent(
Lasso
  Validation RMSE: 0.1122
  Validation MAE:  0.0827
  R2 Score:        0.9128
  CV RMSE (5-fold): 0.1138
Random Forest
  Validation RMSE: 0.1322
  Validation MAE:  0.0908
  R2 Score:        0.8789
  CV RMSE (5-fold): 0.1386
Gradient Boosting
  Validation RMSE: 0.1195
  Validation MAE:  0.0842
  R2 Score:        0.9011
  CV RMSE (5-fold): 0.1230
Best model: Ridge (CV RMSE: 0.1120)
Saved best model to ../models/house_price_model.pkl
(venv) PS D:\Courses_Playlists\Python_Projects\house-price-prediction\src>Show moreIt ran successfully end to end. Let's break down what happened:
Results summary:

Ridge won on cross-validated RMSE (0.1120) — slightly edging out Lasso (0.1138)
All models are performing reasonably well — R² around 0.88-0.91 means the models explain ~88-91% of the price variance, which is solid for this dataset
Interestingly, Random Forest did worst here — a bit counterintuitive since tree ensembles are usually strong, but with only ~1450 rows and heavy one-hot encoding (which creates lots of sparse binary columns), linear models with regularization (Ridge/Lasso) often do better on this specific dataset — that's a known characteristic of Ames Housing, not a mistake in our pipeline

About that yellow warning (Lasso ConvergenceWarning):
This just means Lasso's optimizer didn't fully converge within default iteration limits — not an error, just a nudge that we could tune it further (increase max_iter or adjust alpha). Since Lasso wasn't our best model anyway, it's not something to fix right now — just good to understand what it means.
Model saved: models/house_price_model.pkl now holds your trained Ridge pipeline (preprocessing + model bundled together) — ready to load and predict on new data anytime.
Quick check before we continue:Q: What's next?
A: Write predict.py + README, then push to GitHubCommenced crafting prediction module implementationCommenced crafting prediction module implementationCopy this into your src/predict.py:
pythonimport pandas as pd
import numpy as np
import joblib

from data_preprocessing import load_processed_data, get_feature_lists


MODEL_PATH = '../models/house_price_model.pkl'
TRAIN_PATH = '../data/processed/train_cleaned.csv'
TEST_PATH = '../data/processed/test_cleaned.csv'
OUTPUT_PATH = '../reports/predictions.csv'


def main():
    model = joblib.load(MODEL_PATH)

    train, test = load_processed_data(TRAIN_PATH, TEST_PATH)

    numeric_cols, nominal_cols, ordinal_cols = get_feature_lists(train)
    feature_cols = numeric_cols + nominal_cols + ordinal_cols

    X_test = test[feature_cols]

    log_preds = model.predict(X_test)
    final_preds = np.expm1(log_preds)

    submission = pd.DataFrame({
        'Id': test['Id'],
        'SalePrice': final_preds
    })

    submission.to_csv(OUTPUT_PATH, index=False)
    print(f'Predictions saved to {OUTPUT_PATH}')
    print(submission.head())


if __name__ == '__main__':
    main()
What it does: loads the saved Ridge pipeline, runs it on the test set, then converts predictions back from log-scale to real dollars using np.expm1 (undoing the log1p from earlier), and saves a clean Id, SalePrice CSV — the standard Kaggle submission format.
Run it (still inside src/, venv active):
powershellpython predict.py
Paste the output — should show the save confirmation plus a preview of predicted prices.(venv) PS D:\Courses_Playlists\Python_Projects\house-price-prediction\src> python predict.py
Predictions saved to ../reports/predictions.csv
     Id      SalePrice
0  1461  115295.865299
1  1462  141804.119494
2  1463  175909.537963
3  1464  196141.126996
4  1465  193092.892531
(venv) PS D:\Courses_Playlists\Python_Projects\house-price-prediction\src>Predictions look sensible — realistic dollar values, no negatives or absurd numbers. Full pipeline works end-to-end: raw data → cleaned → engineered → trained → predicted.
Now let's write the README.md — this is what makes your GitHub repo actually presentable to anyone looking at your portfolio.Project README for GitHubProject README for GitHubCopy this into your README.md at the project root:
markdown# House Price Prediction

A regression pipeline that predicts house sale prices using the Ames Housing dataset (Kaggle's House Prices - Advanced Regression Techniques competition). Covers the full ML workflow: data cleaning, feature engineering, preprocessing pipelines, model comparison, and evaluation.

## Overview

This project predicts `SalePrice` for houses in Ames, Iowa based on 79 explanatory features (square footage, quality ratings, neighborhood, year built, etc). The target is log-transformed during training to handle its right-skewed distribution, then converted back to dollars for the final predictions.

## Dataset

- Source: [Kaggle - House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
- 1460 training rows, 1459 test rows, 79 features
- Not included in this repo (see `.gitignore`) — download `train.csv`/`test.csv` from Kaggle and place them in `data/raw/`

## Approach

**Data cleaning**
- Missing values handled based on *why* they're missing: features like `PoolQC`/`GarageType` are filled with `"None"` (the house simply lacks that feature), while `LotFrontage` is imputed using the median per neighborhood
- Removed two known outliers (very large homes with abnormally low sale prices)

**Feature engineering**
- `TotalSF`: combined basement + 1st floor + 2nd floor square footage
- `HouseAge`, `YearsSinceRemodel`: derived from year columns relative to sale year
- `TotalBath`: consolidated full/half bathrooms (above and below ground) into one metric

**Preprocessing pipeline** (`src/data_preprocessing.py`)
- Numeric features: median imputation + standard scaling
- Nominal categorical features (e.g. `Neighborhood`, `MSZoning`): one-hot encoded
- Ordinal quality ratings (e.g. `ExterQual`, `KitchenQual`): ordinal-encoded preserving their natural rank (Po < Fa < TA < Gd < Ex)

**Modeling** (`src/train.py`)
Compared five models using 5-fold cross-validation: Linear Regression, Ridge, Lasso, Random Forest, and Gradient Boosting. Selected the best performer based on cross-validated RMSE.

| Model | Validation RMSE | R2 |
|---|---|---|
| Ridge (best) | 0.1166 | 0.906 |
| Lasso | 0.1122 | 0.913 |
| Gradient Boosting | 0.1195 | 0.901 |
| Linear Regression | 0.1218 | 0.897 |
| Random Forest | 0.1322 | 0.879 |

*(RMSE reported on log-transformed SalePrice)*

## Project Structure
house-price-prediction/
├── data/
│   ├── raw/              # original Kaggle CSVs (not tracked)
│   └── processed/        # cleaned/engineered data
├── notebooks/
│   └── 01_eda.ipynb       # exploratory analysis, cleaning, feature engineering
├── src/
│   ├── data_preprocessing.py  # pipeline: encoding, scaling, imputation
│   ├── train.py                # trains and compares models, saves best
│   └── predict.py              # generates predictions on test set
├── models/                # saved trained pipeline (.pkl)
├── reports/                # output predictions, figures
└── requirements.txt

## Usage

```bash
# set up environment
python -m venv venv
venv\Scripts\Activate.ps1      # Windows
pip install -r requirements.txt

# train
cd src
python train.py

# predict
python predict.py
```

## Tech Stack

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn