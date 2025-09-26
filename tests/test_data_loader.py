# tests/test_data_loader.py

import pytest
import pandas as pd
from src.data_loader import load_data

@pytest.fixture
def sample_dataframe():
    """Creates a sample pandas DataFrame for testing."""
    return pd.DataFrame({'colA': [1, 2, 3], 'colB': ['X', 'Y', 'Z']})

def test_load_data_success(tmp_path, sample_dataframe):
    """Tests successful loading of a valid Parquet file."""
    file_path = tmp_path / "test_data.parquet"
    sample_dataframe.to_parquet(file_path)
    
    loaded_df = load_data(str(file_path))
    
    assert loaded_df is not None
    pd.testing.assert_frame_equal(loaded_df, sample_dataframe)

def test_load_data_file_not_found(caplog):
    """Tests that the function returns None and logs an error for a missing file."""
    result = load_data("non_existent_file.parquet")
    
    assert result is None
    assert "Error: The file was not found" in caplog.text

def test_load_data_corrupt_file(tmp_path, caplog):
    """Tests that the function returns None and logs an error for a non-Parquet file."""
    file_path = tmp_path / "corrupt.parquet"
    file_path.write_text("this is not a parquet file")
    
    result = load_data(str(file_path))
    
    assert result is None
    assert "An unexpected error occurred while loading data" in caplog.text