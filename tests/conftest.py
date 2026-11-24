import pytest

from metro_apu_failure.spark import get_spark


@pytest.fixture(scope="session")
def spark():
    """Use get_spark to create session for testing, when done stop it."""
    session = get_spark(app_name="tests", master="local[2]")
    yield session
    session.stop()
