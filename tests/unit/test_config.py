from metro_apu_failure.config import Settings, WindowConfig

SETTINGS_ENV_VARS = ["APP_ENV", "MLFLOW_TRACKING_URI", "PUSHGATEWAY_URL", "RELOAD_INTERVAL_SECS", "LOG_LEVEL"]


def test_settings_defaults_without_env(monkeypatch):
    for name in SETTINGS_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    settings = Settings()
    assert settings.app_env == "dev"
    assert settings.mlflow_tracking_uri == "sqlite:///mlflow.db"
    assert settings.pushgateway_url == "localhost:9091"
    assert settings.reload_interval_secs == 60
    assert settings.log_level == "INFO"


def test_settings_read_from_env(monkeypatch):
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("RELOAD_INTERVAL_SECS", "5")
    settings = Settings()
    assert settings.app_env == "test"
    assert settings.reload_interval_secs == 5


def test_window_config_follows_overrides():
    config = WindowConfig(window_length_minutes=30)
    assert config.length == "30 minutes"
    assert config.min_valid_rows == 144
