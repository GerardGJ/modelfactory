import numpy as np
import pandas as pd
import pytest

from modelfactory.config.config_schemas import SplitConfig
from modelfactory.data.splitter import split_data

TARGET = "target"
N_ROWS = 1000
POSITIVE_RATE = 0.3  # imbalanced on purpose, so stratification actually matters


@pytest.fixture
def df() -> pd.DataFrame:
    """Synthetic dataset: no files, fully deterministic."""
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "feature_a": rng.normal(size=N_ROWS),
            "feature_b": rng.integers(0, 10, size=N_ROWS),
            TARGET: (rng.random(N_ROWS) < POSITIVE_RATE).astype(int),
        }
    )


@pytest.fixture
def split_cfg() -> SplitConfig:
    return SplitConfig(test_size=0.2, validation_size=0.2, stratify=True)


def test_split_sizes_match_config(df, split_cfg):
    splits = split_data(cfg_split=split_cfg, df=df, target=TARGET, seed=42)

    n_train = len(splits["x_train"])
    n_val = len(splits["x_val"])
    n_test = len(splits["x_test"])

    assert n_train + n_val + n_test == len(df)
    # validation_size is a fraction of the TOTAL dataset, not of the remainder
    assert n_test == pytest.approx(N_ROWS * split_cfg.test_size, abs=1)
    assert n_val == pytest.approx(N_ROWS * split_cfg.validation_size, abs=1)


def test_features_and_target_are_aligned(df, split_cfg):
    splits = split_data(cfg_split=split_cfg, df=df, target=TARGET, seed=42)

    for part in ("train", "val", "test"):
        x, y = splits[f"X_{part}"], splits[f"y_{part}"]
        assert x.index.equals(y.index)
        assert TARGET not in x.columns


def test_splits_do_not_overlap(df, split_cfg):
    """No leakage: a row belongs to exactly one split."""
    splits = split_data(cfg_split=split_cfg, df=df, target=TARGET, seed=42)

    train = set(splits["X_train"].index)
    val = set(splits["X_val"].index)
    test = set(splits["X_test"].index)

    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)
    assert train | val | test == set(df.index)


def test_same_seed_gives_identical_splits(df, split_cfg):
    a = split_data(cfg_split=split_cfg, df=df, target=TARGET, seed=42)
    b = split_data(cfg_split=split_cfg, df=df, target=TARGET, seed=42)

    for key in a:
        assert a[key].index.equals(b[key].index)


def test_different_seed_gives_different_splits(df, split_cfg):
    a = split_data(cfg_split=split_cfg, df=df, target=TARGET, seed=42)
    b = split_data(cfg_split=split_cfg, df=df, target=TARGET, seed=7)

    assert not a["X_test"].index.equals(b["X_test"].index)


def test_stratification_preserves_class_ratio(df, split_cfg):
    splits = split_data(cfg_split=split_cfg, df=df, target=TARGET, seed=42)
    overall = df[TARGET].mean()

    for part in ("train", "val", "test"):
        assert splits[f"y_{part}"].mean() == pytest.approx(overall, abs=0.01)


def test_split_works_without_stratification(df):
    cfg = SplitConfig(test_size=0.2, validation_size=0.2, stratify=False)
    splits = split_data(cfg_split=cfg, df=df, target=TARGET, seed=42)

    total = sum(len(splits[f"X_{p}"]) for p in ("train", "val", "test"))
    assert total == len(df)
