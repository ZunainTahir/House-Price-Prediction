import pandas as pd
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