from datetime import datetime, timedelta

import pandas as pd

from metro_apu_failure.training_set import add_states, build_training_set, load_failures

FAILURE_HEADER = "report_id,event_id,start,end,maintenance,healthy,failure_type,severity,note\n"


def write_failures(tmp_path, lines):
    """write small mock failure csv."""
    path = tmp_path / "failures.csv"
    path.write_text(FAILURE_HEADER + "\n".join(lines) + "\n")
    return path


def make_windows(*ends, usable=True):
    """make 60 min gold windows"""
    return pd.DataFrame(
        {
            "window_start": [end - timedelta(minutes=60) for end in ends],
            "window_end": list(ends),
            "is_usable": usable,
        }
    )


EVENT = pd.DataFrame(
    {
        "event_id": ["E01"],
        "start": [datetime(2020, 5, 1, 10)],
        "end": [datetime(2020, 5, 1, 12)],
        "healthy": [datetime(2020, 5, 1, 15)],
    }
)
NO_EPISODES = pd.DataFrame({"start": pd.to_datetime([]), "end": pd.to_datetime([])})


def test_load_failures_merges_event(tmp_path):
    path = write_failures(
        tmp_path,
        [
            "1,E01,2020-05-01 00:00:00,2020-05-01 23:59:00,,2020-05-03 01:30:00,air_leak,high,",
            "2,E01,2020-05-02 00:00:00,2020-05-02 01:30:00,,2020-05-03 01:30:00,unknown,high,",
        ],
    )

    events = load_failures(path)

    assert len(events) == 1
    assert events.loc[0, "start"] == datetime(2020, 5, 1, 0, 0)  # start
    assert events.loc[0, "end"] == datetime(2020, 5, 2, 1, 30)  #  end


def test_add_states_labels_failure_window_with_event():
    windows = make_windows(datetime(2020, 5, 1, 11))

    result = add_states(windows, EVENT)

    assert result.loc[0, "label"] == 1
    assert result.loc[0, "event_id"] == "E01"


def test_add_states_boundaries_are_start_exclusive_end_inclusive():
    windows = make_windows(datetime(2020, 5, 1, 10), datetime(2020, 5, 1, 12))

    result = add_states(windows, EVENT)

    assert result["label"].tolist() == [0, 1]


def test_add_states_window_before_event_stays_healthy():
    windows = make_windows(datetime(2020, 5, 1, 9))

    result = add_states(windows, EVENT)

    assert result.loc[0, "label"] == 0
    assert result.loc[0, "event_id"] is None


def test_add_states_failure_over_buffer():
    events = pd.concat(
        [
            EVENT,
            pd.DataFrame(
                {
                    "event_id": ["E02"],
                    "start": [datetime(2020, 5, 1, 12, 30)],
                    "end": [datetime(2020, 5, 1, 13, 30)],
                    "healthy": [datetime(2020, 5, 1, 16)],
                }
            ),
        ],
        ignore_index=True,
    )
    windows = make_windows(datetime(2020, 5, 1, 13))

    result = add_states(windows, events)

    assert result.loc[0, "label"] == 1
    assert result.loc[0, "event_id"] == "E02"


def test_build_training_set_drops_buffer_windows():
    windows = make_windows(datetime(2020, 5, 1, 11), datetime(2020, 5, 1, 13))
    result = build_training_set(windows, EVENT, NO_EPISODES)

    assert result["window_end"].tolist() == [datetime(2020, 5, 1, 11)]


def test_build_training_set_drops_unusable_and_february():
    windows = pd.concat(
        [
            make_windows(datetime(2020, 2, 15, 12)),
            make_windows(datetime(2020, 3, 15, 12), usable=False),
            make_windows(datetime(2020, 3, 16, 12)),
        ],
        ignore_index=True,
    )

    result = build_training_set(windows, EVENT, NO_EPISODES)

    assert result["window_end"].tolist() == [datetime(2020, 3, 16, 12)]


def test_build_training_set_assigns_split_by_time():
    windows = make_windows(datetime(2020, 5, 31, 23), datetime(2020, 6, 15), datetime(2020, 7, 15))

    result = build_training_set(windows, EVENT, NO_EPISODES)

    assert result["split"].tolist() == ["train", "val", "test"]
