from datetime import datetime, timedelta

import pandas as pd

from metro_apu_failure.train import evaluate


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
