import pandas as pd
import numpy as np
from src.data.ingestion import get_data
def create_datetime(data: pd.DataFrame) -> pd.DataFrame:
 
    df = get_data()

    df['datetime'] = pd.to_datetime(
        df[['year', 'month', 'day', 'hour']]
    )

    return df
def create_time_features(data: pd.DataFrame) -> pd.DataFrame:

    df = data.copy()

    df['day_of_week'] = df['datetime'].dt.dayofweek
    df = df.sort_values(['datetime', 'station']).reset_index(drop=True)
    return df