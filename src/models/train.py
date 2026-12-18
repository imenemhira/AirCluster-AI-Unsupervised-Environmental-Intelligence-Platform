
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from src.preprocessing.cleaning import CleaningTransformer


def train_models(X_train, y_train):

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("PM2.5 Prediction")

    numeric_features = X_train.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    preprocessor = ColumnTransformer([
        ("num", "passthrough", numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ])

    models = {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            random_state=42
        )
    }

    tscv = TimeSeriesSplit(n_splits=5)

    results = []

    print("Starting model training...")
    print("MLflow URI:", mlflow.get_tracking_uri())

    for name, estimator in models.items():

        pipeline = Pipeline([
            ("cleaning", CleaningTransformer()),
            ("preprocessing", preprocessor),
            ("model", estimator)
        ])

        with mlflow.start_run(run_name=name):

            print(f"Training {name}...")

            scores = cross_val_score(
                pipeline,
                X_train,
                y_train,
                cv=tscv,
                scoring="neg_mean_absolute_error",
                n_jobs=-1
            )

            mae_scores = -scores

            mlflow.log_param("model", name)
            mlflow.log_param("cv_folds", 5)

            mlflow.log_metric("mean_mae", float(mae_scores.mean()))
            mlflow.log_metric("std_mae", float(mae_scores.std()))

            for i, score in enumerate(mae_scores):
                mlflow.log_metric(
                    f"fold_{i + 1}_mae",
                    float(score)
                )

            pipeline.fit(X_train, y_train)

            mlflow.sklearn.log_model(
                pipeline,
                artifact_path="model"
            )

            results.append({
                "Model": name,
                "Mean MAE": mae_scores.mean(),
                "Std MAE": mae_scores.std()
            })

            print(f"{name} completed. MAE: {mae_scores.mean():.4f}")

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values("Mean MAE")

    print("\nModel comparison:")
    print(results_df)
    print("\nTraining completed!")

    return results_df


if __name__ == "__main__":

    from src.data.ingestion import get_data
    from pathlib import Path
    from src.features.feature_engineering import (
        create_datetime,
        create_time_features
    )
    from src.features.data_preparation import prepare_data
    from src.features.data_split import split_data

    df = get_data(Path('data/raw/test.csv'))

    df = create_datetime(df)
    df = create_time_features(df)

    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = split_data(X, y)

    results = train_models(X_train, y_train)

