import pandas as pd
import numpy as np
from src.data.ingestion import get_data
from pathlib import Path
def cleaning_data(input_path: Path)-> pd.DataFrame :
    df_clean=get_data(input_path)
    df_clean=df_clean.drop(columns=['No'])
    numerical_cols=df_clean.select_dtypes(include=np.number).columns
    df_clean = df_clean.sort_values(
    ['station', 'year', 'month', 'day', 'hour']
)
    df_clean[numerical_cols] = (
    df_clean.groupby('station')[numerical_cols]
    .transform(lambda x: x.interpolate(method='linear', limit=3))
)

    df_clean['wd'] = (
    df_clean.groupby('station')['wd']
    .transform(lambda x: x.ffill(limit=3))
)
    df_clean[numerical_cols] = (
        df_clean.groupby('station')[numerical_cols]
        .transform(lambda x: x.ffill(limit=3).bfill(limit=3))
    )
    df_clean = df_clean.dropna()
    df_clean = df_clean.drop_duplicates()
    return df_clean
    