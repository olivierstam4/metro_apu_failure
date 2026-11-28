import logging

from metro_apu_failure.bronze import run_bronze
from metro_apu_failure.gold import run_gold
from metro_apu_failure.silver import run_silver
from metro_apu_failure.train import run_train
from metro_apu_failure.training_set import run_training_set

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def main() -> None:
    """Run the entire pipeline"""
    logging.getLogger("mlflow").setLevel(logging.ERROR)  # Hide INFO logs from MLflow
    logging.getLogger("py4j").setLevel(logging.WARNING)  # Hide INFO logs from Py4J

    logging.info("Starting the data processing pipeline...")
    run_bronze()
    logging.info("Bronze step completed.")
    run_silver()
    logging.info("Silver step completed.")
    run_gold()
    logging.info("Gold step completed.")
    run_training_set()
    logging.info("Training set step completed.\n Starting model training...")
    run_train()
    logging.info("Model training completed.")


if __name__ == "__main__":
    main()
