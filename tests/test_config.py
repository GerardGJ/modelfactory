import pytest
from pydantic import ValidationError

from modelfactory.config.config_schemas import FloatParam, IntParam, SplitConfig


def test_split_sizes_must_leave_training_data():
    with pytest.raises(ValidationError, match="must be < 1"):
        SplitConfig(test_size=0.5, validation_size=0.5)


def test_int_range_low_is_lower_than_high():
    with pytest.raises(ValidationError, match="must be lower than"):
        IntParam(type="int", low=5, high=3)


def test_float_range_low_is_lower_than_high():
    with pytest.raises(ValidationError, match="must be lower than"):
        FloatParam(type="float", low=5.6, high=5.2)
