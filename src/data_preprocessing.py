
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.impute import SimpleImputer


QUALITY_ORDER = ['None', 'Po', 'Fa', 'TA', 'Gd', 'Ex']

ORDINAL_COLS = [
    'ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond',
    'HeatingQC', 'KitchenQual', 'FireplaceQu', 'GarageQual', 'GarageCond'
]


def load_processed_data(train_path, test_path):
    """Load the cleaned/feature-engineered CSVs saved from the EDA notebook."""
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    return train, test


def get_feature_lists(df):
    """
    Split a dataframe's columns into ordinal, nominal (one-hot), and
    numeric groups, excluding target/id columns.
    """
    exclude = ['Id', 'SalePrice', 'SalePrice_log']

    ordinal_cols = [c for c in ORDINAL_COLS if c in df.columns]

    numeric_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c not in exclude and c not in ordinal_cols
    ]

    nominal_cols = [
        c for c in df.select_dtypes(include=['object']).columns
        if c not in exclude and c not in ordinal_cols
    ]

    return numeric_cols, nominal_cols, ordinal_cols


def build_preprocessor(numeric_cols, nominal_cols, ordinal_cols):
    """
    Build a ColumnTransformer that:
      - scales numeric columns
      - one-hot encodes nominal (unordered) categorical columns
      - ordinal-encodes quality-rating columns using QUALITY_ORDER
    """
    numeric_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    nominal_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    ordinal_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('ordinal', OrdinalEncoder(
            categories=[QUALITY_ORDER] * len(ordinal_cols),
            handle_unknown='use_encoded_value',
            unknown_value=-1
        ))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_pipeline, numeric_cols),
        ('nom', nominal_pipeline, nominal_cols),
        ('ord', ordinal_pipeline, ordinal_cols)
    ])

    return preprocessor