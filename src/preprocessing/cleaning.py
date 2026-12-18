import pandas as pd
import numpy as np


def remove_unnecessary_columns(data):
    df = data.copy()
    return df.drop(columns=['No'], errors='ignore')


def remove_duplicates(data):
    df = data.copy()
    return df.drop_duplicates()


def sort_data(data):
    df = data.copy()
    return df.sort_values(
        ['station', 'year', 'month', 'day', 'hour']
    )


def fill_numerical_missing(data):
    df = data.copy()

    numerical_cols = df.select_dtypes(
        include=np.number
    ).columns.difference(['year', 'month', 'day', 'hour'])

    df[numerical_cols] = (
        df.groupby('station')[numerical_cols]
        .transform(lambda x: x.ffill(limit=3))
    )

    return df


def fill_categorical_missing(data):
    df = data.copy()

    df['wd'] = (
        df.groupby('station')['wd']
        .transform(lambda x: x.ffill(limit=3))
    )

    return df


def cleaning_data(data):

    df = remove_unnecessary_columns(data)
    df = remove_duplicates(df)
    df = sort_data(df)
    df = fill_numerical_missing(df)
    df = fill_categorical_missing(df)

    return df.reset_index(drop=True)