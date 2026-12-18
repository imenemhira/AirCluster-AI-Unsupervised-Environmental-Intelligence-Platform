import pandas as pd


def create_datetime(data: pd.DataFrame) -> pd.DataFrame:

    df = data.copy()

    df['datetime'] = pd.to_datetime(
        df[['year', 'month', 'day', 'hour']]
    )

    return df


def create_time_features(data: pd.DataFrame) -> pd.DataFrame:

    df = data.copy()

    df['day_of_week'] = df['datetime'].dt.dayofweek

    df = df.sort_values(
        ['datetime', 'station']
    ).reset_index(drop=True)

    return df