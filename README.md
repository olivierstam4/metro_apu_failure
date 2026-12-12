# Metro APU failure detection

This project detects air leaks in the air compressor (APU) of a Porto metro train, using its sensor data (MetroPT-3).
 
The idea: every 5 minutes, look at the last hour of sensor readings and decide whether the compressor is in a failure state right now. When a leak starts, the compressor keeps loading non-stop, gets hot and can't build pressure anymore, and that shows up clearly in the data.

This project is for the course Engineering Production Ready ML/AI Systems, with the focus on the pipeline. The model is a simple solution.

## Quickstart

Requirements: [uv](https://docs.astral.sh/uv/), `make` and Java >= 17.

```bash
make setup      # install all dependencies 
make data       # download the dataset and check it isn't corrupted
make pipeline   # run the whole pipeline: raw data -> features -> trained model
make test       # (optional) run the tests 
```

## Pipeline 
`make pipeline` runs these steps in order:
 
1. **Bronze:** reads the raw CSV, fixes the types, and saves it as Parquet (one folder per day).
2. **Silver:** adds quality flags for gaps, warm-up after the train was off, and frozen sensors. Nothing gets deleted, bad rows are only marked.
3. **Gold:** turns the readings into 60-minute windows (a new one every 5 minutes) with 12 features each, like how much of the hour the compressor was loading or how hot the oil got.
4. **Training set:** adds the labels from the failure reports, drops what the model shouldn't learn from (February, recovery periods, unclear episodes), and splits by time: train Mar–May, validation June, test Jul–Aug.
5. **Train:** trains a RandomForest, compares it with a simple rule (loading more than 90% of the hour, purely to see if ML adds anything), and saves it in MLflow as the `champion` model.
Bronze, silver and gold use PySpark. The training set and the model use pandas and scikit-learn.
 
## Repository layout

## Where things are
 
```text
src/metro_apu_failure/   the pipeline code, one file per step
tests/unit/              unit tests for every step
tests/integration/       integration tests (shared fixtures in tests/conftest.py)
scripts/                 dataset download
config/                  failure reports (labels) and unclear episodes, curated by hand
docs/dataset_info.md     what I found in the data and why I made each decision
data/                    downloaded data and pipeline output (not in git)
```
 
Create a local .env file in the infra/ folder with the following information
```text
POSTGRES_USER=<<User>>
POSTGRES_PASSWORD=<<Password>>
POSTGRES_DB=<<database>>
```
## Data

**MetroPT-3**: 1,5M+ rows of data consisting of 15 attributes for every 10 s from one train's compressor, ranging from February to August 2020.

- Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset).
- Failure labels:
  - `config/failures.csv`: the 4 failure reports listed on UCI.
  - `config/failures_expert.csv`: the 21 expert reports in Table II of Davari et al. (2021).

  Several corrections have been made and can be found in the 'note' column.
- EDA findings and design decisions: [`docs/dataset_info.md`](docs/dataset_info.md).

## References

- Davari, N., Veloso, B., Ribeiro, R. P., & Gama, J. (2021). *MetroPT-3 Dataset* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5VW3R
- Davari, N., Veloso, B., Ribeiro, R. P., Pereira, P. M., & Gama, J. (2021). Predictive maintenance based on anomaly detection using deep learning for air production unit in the railway industry. *2021 IEEE 8th International Conference on Data Science and Advanced Analytics (DSAA)*. https://doi.org/10.1109/DSAA53316.2021.9564181