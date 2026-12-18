import pandas as pd
import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin


def cleaning_data(data: pd.DataFrame) -> pd.DataFrame:

    df = data.copy()

    df = df.drop(columns=['No'], errors='ignore')

    numerical_cols = df.select_dtypes(
        include=np.number
    ).columns.difference(['year', 'month', 'day', 'hour'])

    df[numerical_cols] = (
        df.groupby('station')[numerical_cols]
        .transform(lambda x: x.ffill(limit=3))
    )

    df['wd'] = (
        df.groupby('station')['wd']
        .transform(lambda x: x.ffill(limit=3))
    )

    return df


class CleaningTransformer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return cleaning_data(X)