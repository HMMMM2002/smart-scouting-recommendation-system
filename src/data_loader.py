import pandas as pd
from config import PROCESSED_FEATURES_PATH

def load_local_features(path=PROCESSED_FEATURES_PATH):
    return pd.read_parquet(path)