"""
Data loading and validation module for the Water Quality semi-supervised project.
"""

import os
import pandas as pd
from typing import Tuple, List

EXPECTED_COLUMNS: List[str] = [
    'ph', 'Hardness', 'Solids', 'Chloramines', 'Sulfate',
    'Conductivity', 'Organic_carbon', 'Trihalomethanes', 'Turbidity', 'Potability'
]

def load_and_validate_data(filepath: str) -> pd.DataFrame:
    """
    Loads dataset from CSV file and validates expected schema and data integrity.
    
    Parameters
    ----------
    filepath : str
        Path to the water_potability.csv file.
        
    Returns
    -------
    pd.DataFrame
        Validated pandas DataFrame.
        
    Raises
    ------
    FileNotFoundError
        If file does not exist.
    ValueError
        If required columns are missing or target values are invalid.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset file not found at: '{filepath}'")
        
    df = pd.read_csv(filepath)
    
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")
        
    unique_targets = set(df['Potability'].dropna().unique())
    if not unique_targets.issubset({0, 1}):
        raise ValueError(f"Target column 'Potability' contains invalid values: {unique_targets}. Expected {0, 1}.")
        
    return df
