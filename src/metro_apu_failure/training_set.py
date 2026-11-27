from pathlib import Path

import pandas as pd

from metro_apu_failure import config
from metro_apu_failure.spark import get_spark


def load_failures(failure_path: Path):
    """Merge failures with same event_id into one row"""
    failures = pd.read_csv(failure_path, parse_dates=["start", "end", "healthy"])
    return failures.groupby("event_id", as_index=False).agg(
        start=("start", "min"), end=("end", "max"), healthy=("healthy", "max")
    )


def add_states(windows: pd.DataFrame, events: pd.DataFrame):
    """Give every window a state (healthy, in_buffer, in_failure)
    failure = start <window_end <=end
    buffer = end < window_end <= healthy
    healthy = rest"""
    out_df = windows.copy()
    out_df["state"] = "healthy"
    out_df["event_id"] = None
    predict_time = out_df["window_end"]

    for event in events.itertuples():  # only write on windows that are healthy and in the buffer
        in_buffer = (predict_time > event.end) & (predict_time <= event.healthy) & (out_df["state"] == "healthy")
        out_df.loc[in_buffer, "state"] = "in_buffer"

    for event in events.itertuples():  # now mark failures within the buffer
        in_failure = (predict_time > event.start) & (predict_time <= event.end)
        out_df.loc[in_failure, "state"] = "in_failure"
        out_df.loc[in_failure, "event_id"] = event.event_id

    out_df["label"] = (out_df["state"] == "in_failure").astype(int)
    return out_df


def build_training_set(
    gold: pd.DataFrame, events: pd.DataFrame, episodes: pd.DataFrame, split: config.SplitConfig = config.SPLIT
) -> pd.DataFrame:
    windows = add_states(gold, events)
    keep = (
        windows["is_usable"]
        & (windows["state"] != "in_buffer")
        & (windows["window_end"] >= pd.Timestamp(split.train_start))
    )

    for episode in episodes.itertuples():
        overlapping = (windows["window_start"] < episode.end) & (windows["window_end"] > episode.start)
        keep &= ~(overlapping & (windows["label"] == 0))

    out_df = windows[keep].copy()

    out_df["split"] = "train"
    out_df.loc[out_df["window_end"] >= pd.Timestamp(split.val_start), "split"] = "val"
    out_df.loc[out_df["window_end"] >= pd.Timestamp(split.test_start), "split"] = "test"

    return out_df.sort_values("window_end").reset_index(drop=True)


def run_training_set(
    gold_path: str | Path = config.PATHS.gold,
    output_path: str | Path = config.PATHS.training_set,
    failure_path: str | Path = config.PATHS.failures,
    episode_path: str | Path = config.PATHS.episodes,
) -> None:
    gold = get_spark().read.parquet(str(gold_path)).toPandas()
    events = load_failures(failure_path)
    episodes = pd.read_csv(episode_path, parse_dates=["start", "end"])
    training_set = build_training_set(gold, events, episodes)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    training_set.to_parquet(output_path, index=False)
