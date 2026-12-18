import pandas as pd
import numpy as np
from pathlib import Path
from src.data.ingestion import get_data
def prepare_data(data)-> pd.DataFrame :
     X=data.dropna(subset=['PM2.5'])
     y=data['PM2.5']
     return X ,y