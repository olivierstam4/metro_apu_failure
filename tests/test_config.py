from metro_apu_failure.config import WindowConfig


def test_window_config_follows_overrides():
    config = WindowConfig(window_length_minutes=30)
    assert config.length == "30 minutes"
    assert config.min_valid_rows == 144
