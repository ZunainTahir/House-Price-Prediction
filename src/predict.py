import pandas as pd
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