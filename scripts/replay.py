import argparse
import os
import time
import warnings

import httpx
import pandas as pd

warnings.filterwarnings("ignore", category=DeprecationWarning)  # annoying warnings

API_URL = os.environ.get("API_URL", "http://localhost:8000/predict")
CSV = "data/raw/metropt3.csv"
COLUMNS = [
    "timestamp",
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current",
    "COMP",
    "LPS",
]
WINDOW = pd.Timedelta(minutes=90)


def load_data(start, end):
    """Read the csv and keep only the readings we need."""
    data = pd.read_csv(CSV, usecols=COLUMNS, parse_dates=["timestamp"])
    data = data[(data["timestamp"] >= start - WINDOW) & (data["timestamp"] < end)].copy()
    data["COMP"] = data["COMP"].astype(int)
    data["LPS"] = data["LPS"].astype(int)
    return data


def make_body(data, window_end):
    """All readings of the 90 minutes before window_end, in the format the API wants."""
    rows = data[(data["timestamp"] >= window_end - WINDOW) & (data["timestamp"] < window_end)]
    rows = rows.assign(timestamp=rows["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S"))
    return {"readings": rows.to_dict(orient="records")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2020-07-15 10:00")
    parser.add_argument("--end", default="2020-07-15 20:00")
    parser.add_argument("--pause", type=float, default=1.0, help="seconds between requests")
    args = parser.parse_args()

    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end)
    data = load_data(start, end)
    print(f"replay {start} -> {end} against {API_URL}")

    alarm = False
    window_end = start
    while window_end < end:
        body = make_body(data, window_end)
        if not body["readings"]:
            print(window_end, "no data")
        else:
            try:
                response = httpx.post(API_URL, json=body, timeout=60)
                if response.status_code != 200:
                    print(window_end, response.status_code, response.text)
                elif response.json()["status"] != "ok":
                    print(window_end, response.json()["status"])
                else:
                    answer = response.json()
                    if answer["failure"] and not alarm:
                        print(">>> ALARM STARTS")
                    if not answer["failure"] and alarm:
                        print("<<< alarm ends")
                    alarm = answer["failure"]
                    print(f"{window_end}  p={answer['probability']:.2f}  {'ALARM' if alarm else ''}")
            except httpx.HTTPError as error:
                print(window_end, "request failed:", error)

        window_end += pd.Timedelta(minutes=5)
        time.sleep(args.pause)


if __name__ == "__main__":
    main()
