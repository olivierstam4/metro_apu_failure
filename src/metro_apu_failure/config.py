import os
from dataclasses import dataclass, field
from pathlib import Path


def _get_data_root() -> Path:
    """Reread DATA_ROOT everytime PathsConfig is called"""
    return Path(os.environ.get("DATA_ROOT", "data"))


@dataclass(frozen=True)
class PathConfig:
    """Create relative paths to data directories and files
    All paths are derived from the two roots.
    """

    data_root: Path = field(default_factory=_get_data_root)
    config_dir: Path = Path("config")

    @property
    def raw(self) -> Path:
        return self.data_root / "raw" / "metropt3.csv"

    @property
    def bronze(self) -> Path:
        return self.data_root / "bronze" / "readings"

    @property
    def silver(self) -> Path:
        return self.data_root / "silver" / "readings"

    @property
    def gold(self) -> Path:
        return self.data_root / "gold" / "windows"

    @property
    def training_set(self) -> Path:
        return self.data_root / "gold" / "training_set.parquet"

    @property
    def failures(self) -> Path:
        return self.config_dir / "failures_expert.csv"

    @property
    def episodes(self) -> Path:
        return self.config_dir / "unlabelled_episodes.csv"

    @property
    def predictions(self) -> Path:
        return self.data_root / "predictions"


@dataclass(frozen=True)
class DataConfig:
    """Save raw schema and other data-related configurations here"""

    raw_schema: str = """
        idx INT, timestamp TIMESTAMP,
        TP2 DOUBLE, TP3 DOUBLE, H1 DOUBLE, DV_pressure DOUBLE, Reservoirs DOUBLE,
        Oil_temperature DOUBLE, Motor_current DOUBLE,
        COMP DOUBLE, DV_eletric DOUBLE, Towers DOUBLE, MPG DOUBLE, LPS DOUBLE,
        Pressure_switch DOUBLE, Oil_level DOUBLE, Caudal_impulses DOUBLE
    """
    analog: tuple[str, ...] = (
        "TP2",
        "TP3",
        "H1",
        "DV_pressure",
        "Reservoirs",
        "Oil_temperature",
        "Motor_current",
    )
    digital: tuple[str, ...] = (
        "COMP",
        "DV_eletric",
        "Towers",
        "MPG",
        "LPS",
        "Pressure_switch",
        "Oil_level",
        "Caudal_impulses",
    )


@dataclass(frozen=True)
class QualityConfig:
    """Parameters for silver step"""

    gap_secs: int = 60  # A gap is defined as more then 60 seconds between readings
    long_gap_secs: int = 60 * 60  # A warmup period is triggered after an hour gap
    warmup_secs: int = 30 * 60  # 30 min after a long gap is a warmup
    frozen_secs: int = 5 * 60  # Unchanges readings are seen as frozen after 5min


@dataclass(frozen=True)
class WindowConfig:
    """Parameters for gold step"""

    window_length_minutes: int = 60  # Window length in minutes
    avg_rows_per_minute: int = 6  # average number of rows per minute (used for calculating min_valid_rows)
    stride: str = "5 minutes"  # Stride between windows
    min_coverage: float = 0.8  # Minimum coverage of valid rows in the window

    @property
    def length(self) -> str:
        return f"{self.window_length_minutes} minutes"  # Window length

    @property
    def min_valid_rows(self) -> int:
        """Minimum number of valid rows in window to be tagged usable."""
        return int(self.window_length_minutes * self.avg_rows_per_minute * self.min_coverage)


@dataclass(frozen=True)
class SplitConfig:
    """Training split parameters"""

    train_start: str = "2020-03-01"  # February excluded
    val_start: str = "2020-06-01"
    test_start: str = "2020-07-01"
    episode_duty: float = 0.5  # only LISTS candidate episodes, never drops rows
    episode_merge: str = "1h"  # candidate windows that are < 1 h apart are one episode


@dataclass(frozen=True)
class DriftConfig:
    """Drift parameters"""

    features: tuple[str, ...] = ("avg_loading", "avg_Oil_temperature")
    drift_bins: int = 10
    min_windows: int = 1000  # about 3 day window
    window_days: int = 7  # compare drift over a week, not a day
    drift_epsilon: float = 1e-4
    reference_file: str = "drift_reference.json"


FEATURES = [
    "avg_loading",
    "n_load_starts",
    "avg_TP2",
    "max_TP2",
    "avg_Reservoirs",
    "min_Reservoirs",
    "std_Reservoirs",
    "avg_DV_pressure",
    "avg_Oil_temperature",
    "max_Oil_temperature",
    "avg_Motor_current",
    "max_LPS",
]


@dataclass(frozen=True)
class Settings:
    app_env: str = field(default_factory=lambda: os.environ.get("APP_ENV", "dev"))
    mlflow_tracking_uri: str = field(
        default_factory=lambda: os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    )
    pushgateway_url: str = field(default_factory=lambda: os.environ.get("PUSHGATEWAY_URL", "localhost:9091"))
    reload_interval_secs: int = field(default_factory=lambda: int(os.environ.get("RELOAD_INTERVAL_SECS", "60")))
    log_level: str = field(default_factory=lambda: os.environ.get("LOG_LEVEL", "INFO"))


PATHS = PathConfig()
DATA = DataConfig()
QUALITY = QualityConfig()
WINDOW = WindowConfig()
SPLIT = SplitConfig()
DRIFT = DriftConfig()
SETTINGS = Settings()
