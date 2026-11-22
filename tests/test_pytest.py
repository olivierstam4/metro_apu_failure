import pytest
from metro_apu_failure.pytest_simplefunc import foo


def test_foo():
    assert foo(1, 2) == 3
