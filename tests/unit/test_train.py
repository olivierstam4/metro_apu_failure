from datetime import datetime, timedelta

import pandas as pd

from metro_apu_failure.train import as_good_or_better, evaluate


def test_evaluate_counts_events_and_false_alarms():
    test = pd.DataFrame(
        {
            "window_end": [datetime(2020, 7, 1) + timedelta(weeks=i) for i in range(5)],
            "label": [0, 1, 1, 0, 1],
            "event_id": [None, "E01", "E01", None, "E02"],
        }
    )
    pred = [1, 0, 1, 0, 0]

    result = evaluate(test, pred)

    assert result == {"events_detected": 1, "events_total": 2, "false_alarms_per_week": 0.25}


def metrics(detected, false_alarms):
    "helper output of evaluate() to test as_good_or_better()"
    return {"events_detected": detected, "false_alarms_per_week": false_alarms}


def test_more_events_leads():
    assert as_good_or_better(metrics(3, 2.0), metrics(2, 0.5))


def test_fewer_events_leads():
    assert not as_good_or_better(metrics(2, 0.0), metrics(3, 5.0))


def test_same_events_fewer_false_alarms_wins():
    assert as_good_or_better(metrics(3, 0.5), metrics(3, 1.0))


def test_same_events_more_false_alarms_loses():
    assert not as_good_or_better(metrics(3, 1.5), metrics(3, 1.0))


def test_full_tie_wins():
    assert as_good_or_better(metrics(3, 1.0), metrics(3, 1.0))
