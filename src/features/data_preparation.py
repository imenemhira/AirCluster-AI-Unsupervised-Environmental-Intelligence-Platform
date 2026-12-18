import pandas as pd
import numpy as np
from pathlib import Path
from src.data.ingestion import get_data
def prepare_data(input_path:Path)-> pd.DataFrame :
     df=get_data(input_path)
     X=df.dropna(subset=['PM2.5'])
     y=df['PM2.5']
     return X ,y