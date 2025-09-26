import pandas as pd
import logging
from typing import Optional

def load_data(file_path: str) -> Optional[pd.DataFrame]:
    """
    Loads data from a Parquet file.

    Args:
        file_path (str): The path to the Parquet file.

    Returns:
        Optional[pd.DataFrame]: A pandas DataFrame if successful, else None.
    """
    try:
        logging.info(f"Loading data from {file_path}...")
        df = pd.read_parquet(file_path)
        logging.info("Data loaded successfully.")
        logging.info(f"Data shape: {df.shape}")
        return df
    except FileNotFoundError:
        logging.error(f"Error: The file was not found at {file_path}")
        return None
    except Exception as e:
        logging.error(f"An unexpected error occurred while loading data: {e}")
        return None