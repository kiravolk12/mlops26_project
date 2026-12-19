import os
from dotenv import load_dotenv

import boto3
import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import GroupShuffleSplit

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor

S3_BUCKET = "mlops26-course-bucket"
S3_KEY = "prepared/listings.csv"

def read_s3_csv(bucket, key, s3=None):
    if s3 is None:
        s3 = boto3.client(
            "s3",
            endpoint_url="https://storage.yandexcloud.net",
            region_name="ru-central1",
        )

    response = s3.get_object(Bucket=bucket, Key=key)
    df = pd.read_csv(response["Body"])
    return df

def prepare_data(df_listings):
    df_listings = df_listings.drop_duplicates()

    X = df_listings.drop(columns=["price"])
    y = df_listings["price"]

    return X, y

def split_data(X, y):
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.4,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=X["listing_id"])
    )

    X_train = X.iloc[train_idx].copy()
    X_test = X.iloc[test_idx].copy()

    y_train = y.iloc[train_idx].copy()
    y_test = y.iloc[test_idx].copy()

    X_train = X_train.drop(columns=["listing_id", "snapshot_date"])
    X_test = X_test.drop(columns=["listing_id", "snapshot_date"])

    return X_train, X_test, y_train, y_test

def build_pipeline(X_train, n_estimators=100):
    num_cols = X_train.select_dtypes(include='number').columns
    cat_cols = X_train.select_dtypes(include='object').columns

    num_pipe = Pipeline([
        ('fill', SimpleImputer(strategy='median')),
        ('scale', StandardScaler())
    ])

    category_pipe = Pipeline([
        ('encode', OneHotEncoder(
            handle_unknown='ignore',
            sparse_output=False
        ))
    ])

    prepare = ColumnTransformer([
        ('numbers', num_pipe, num_cols),
        ('category', category_pipe, cat_cols)
    ], remainder='drop')

    pipeline = Pipeline([
        ('prepare', prepare),
        ('model', TransformedTargetRegressor(
            regressor=RandomForestRegressor(
                n_estimators=n_estimators,
                random_state=42
            ),
            func=np.log1p,
            inverse_func=np.expm1
        ))
    ])

    return pipeline

def main():
    df_listings = read_s3_csv(S3_BUCKET, S3_KEY)

    X, y = prepare_data(df_listings)

    X_train, X_test, y_train, y_test = split_data(X, y)

    print("Размер train:", X_train.shape)
    print("Размер test:", X_test.shape)

    pipeline = build_pipeline(X_train)

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    print('MAE:', mean_absolute_error(y_test, y_pred))
    print('RMSE:', root_mean_squared_error(y_test, y_pred))

    MODEL_DIR = "/artifacts"

    os.makedirs(MODEL_DIR, exist_ok=True)

    model_path = os.path.join(MODEL_DIR, "model.pkl")

    with open(model_path, "wb") as file:
        pickle.dump(pipeline, file)

    print("Модель сохранена:", model_path)

if __name__ == "__main__":
    main()