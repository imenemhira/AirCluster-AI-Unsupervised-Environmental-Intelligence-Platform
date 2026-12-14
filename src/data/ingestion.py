import logging
import pandas as pd


logging.basicConfig(format='$(asctime)s-%(levelname)s-%(message)s')
logger=logging.getLogger(__name__)

def get_data(input_path: pd.DataFrame)-> pd.DataFrame :
    logger.info('loadiing data')
    if not input_path.exists():
        raise FileNotFoundError(' file not found')
    else :
        data=pd.read_csv(input_path)
        logger.info('data loaded succefully')
    return data
