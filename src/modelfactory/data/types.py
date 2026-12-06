from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class DataSplits:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    fingerprint: str
    schema: dict
