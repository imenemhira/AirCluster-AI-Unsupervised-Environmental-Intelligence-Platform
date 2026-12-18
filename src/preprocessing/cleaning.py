import pandas as pd
import numpy as np
from src.data.ingestion import get_data
def cleaning_data(data : pd.DataFrame)-> pd.DataFrame :
    data=get_data(data)
    df_clean=data.copy()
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
    df_clean.to_csv('data/processed/cleaned_data.csv',index=False)