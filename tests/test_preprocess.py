import numpy as np
import pandas as pd

from src.data.preprocess import load_raw, split_train_test, scale_features
from src.config import FEATURE_COLUMNS, TARGET_COLUMN

def test_preprocess_shapes():
    df = load_raw()
    train_df, test_df = split_train_test(df)
    pre = scale_features(train_df, test_df)
    assert pre.X_train.shape[1] == len(FEATURE_COLUMNS)
    assert pre.X_test.shape[1] == len(FEATURE_COLUMNS)
    assert pre.X_train.shape[0] == len(pre.y_train)
    assert pre.X_test.shape[0] == len(pre.y_test)
    assert not np.isnan(pre.X_train).any()
    assert set(np.unique(pre.y_train)).issubset({0,1})
