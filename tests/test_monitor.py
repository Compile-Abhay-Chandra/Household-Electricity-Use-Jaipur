
import pytest

from src.mp163.monitor import should_promote


def test_promote_when_improvement_exceeds_threshold():
    assert should_promote(100, 80, 0.12) is True


def test_keep_when_improvement_is_below_threshold():
    assert should_promote(100, 95, 0.12) is False


def test_promote_when_improvement_equals_threshold():
    assert should_promote(100, 88, 0.12) is True


def test_reject_zero_baseline_mae():
    with pytest.raises(ValueError):
        should_promote(0, 10, 0.12)


def test_reject_negative_new_mae():
    with pytest.raises(ValueError):
        should_promote(100, -5, 0.12)


def test_reject_invalid_threshold():
    with pytest.raises(ValueError):
        should_promote(100, 80, 1.5)
