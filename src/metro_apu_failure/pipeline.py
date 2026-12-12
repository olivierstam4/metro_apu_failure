import argparse
import logging
from datetime import date, timedelta

from metro_apu_failure import config
from metro_apu_failure.bronze import run_bronze
from metro_apu_failure.drift import get_drift
from metro_apu_failure.gold import run_gold
from metro_apu_failure.score import score_day
from metro_apu_failure.silver import run_silver
from metro_apu_failure.train import run_train
from metro_apu_failure.training_set import run_training_set

logging.basicConfig(level=config.SETTINGS.log_level, format="%(asctime)s - %(levelname)s - %(message)s")
STEPS = {  # For a modular approach (to show of airflow DAGs)
    "bronze": run_bronze,
    "silver": run_silver,
    "gold": run_gold,
    "training_set": run_training_set,
    "train": run_train,
    "score": score_day,
    "drift": get_drift,
}
DAILY_STEPS = {"bronze", "silver", "gold", "score", "drift"}
DAG_ONLY = {"score", "drift"}  # needs a day, so only daily dag runs them


def main() -> None:
    """Run the parts of pipeline with --step argument"""
    parser = argparse.ArgumentParser(description="Run the pipeline till train, or one step of it.")
    parser.add_argument("--step", choices=STEPS, help="run only this step (default will run everything up till score)")
    parser.add_argument(
        "--date",
        type=date.fromisoformat,
        help="process only this day for bronze, silver, gold, score, drift(format YYYY-MM-DD)",
    )
    args = parser.parse_args()
    logging.getLogger("mlflow").setLevel(logging.ERROR)  # Hide INFO logs from MLflow
    logging.getLogger("py4j").setLevel(logging.WARNING)  # Hide INFO logs from Py4J

    for name in [args.step] if args.step else [step for step in STEPS if step not in DAG_ONLY]:
        logging.info("Starting step: %s", name)
        if args.date and name in DAILY_STEPS:
            STEPS[name](start=str(args.date), end=str(args.date + timedelta(days=1)))
        else:
            STEPS[name]()
        logging.info("Step completed: %s", name)


if __name__ == "__main__":
    main()
