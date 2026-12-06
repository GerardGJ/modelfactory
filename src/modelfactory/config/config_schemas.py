from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SplitConfig(StrictModel):
    test_size: float = Field(0.2, gt=0, lt=1)
    validation_size: float = Field(0.2, gt=0, lt=1)
    stratify: bool = True

    @model_validator(mode="after")
    def check_sizes_leave_training_data(self) -> Self:
        if self.test_size + self.validation_size >= 1:
            raise ValueError(
                f"test_size ({self.test_size}) + validation_size "
                f"({self.validation_size}) must be < 1, "
                "otherwise no data is left for training"
            )
        return self


class DataConfig(StrictModel):
    path: str
    separator: str = ","
    target: str
    split: SplitConfig = SplitConfig()


class ModelConfig(StrictModel):
    type: str
    params: dict = {}


class MetricsConfig(StrictModel):
    primary: str
    additional: list[str] = []


class IntParam(StrictModel):
    type: Literal["int"]
    low: int
    high: int

    @model_validator(mode="after")
    def check_correct_range_configuration_int(self) -> Self:
        if self.low > self.high:
            raise ValueError(
                f"Int param low ({self.low}) must be lower than "
                f"Int param high ({self.high})"
            )


class FloatParam(StrictModel):
    type: Literal["float"]
    low: float
    high: float
    log: bool = False

    @model_validator(mode="after")
    def check_correct_range_configuration_float(self) -> Self:
        if self.low > self.high:
            raise ValueError(
                f"Float param low ({self.low}) must be lower than "
                f"Float param high ({self.high})"
            )


class TuningConfig(StrictModel):
    enabled: bool = False
    n_trials: int = Field(50, gt=0)
    direction: Literal["maximize", "minimize"] = "maximize"
    pruner: str | None = None
    search_space: dict[str, IntParam | FloatParam] = {}


class TrackingConfig(StrictModel):
    tracking_uri: str
    tags: dict = {}


class PromotionConfig(StrictModel):
    metric: str
    min_improvement: float


class RegistryConfig(StrictModel):
    register_best: bool = True
    model_name: str
    promotion: PromotionConfig


class Config(StrictModel):
    project: str
    experiment: str
    seed: int = 42
    data: DataConfig
    model: ModelConfig
    metrics: MetricsConfig
    tuning: TuningConfig = TuningConfig()
    tracking: TrackingConfig
    registry: RegistryConfig
