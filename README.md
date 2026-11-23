# Metro APU failure detection

An end-to-end ML system that detects air-leak failures in the compressor (Air Production Unit) of a Porto metro train. It's built on the MetroPT-3 sensor data. Additional failures have been added, extracted from Davari et al. (2021).

Every 5 minutes, the train's sensor readings for the last hour are scored for failure risk. A nightly batch job scores the whole day, and the model is retrained weekly to combat datadrift (temperature related).

## Quickstart

Requirements: [uv](https://docs.astral.sh/uv/) and `make`.

```bash
make setup   # install dependencies and git hooks
make data    # download and verify the dataset into data/raw/
make test    # run unit tests with coverage
make lint    # check code style (what CI runs)
make format  # fix code style
```

## Repository layout

```text
src/        Python code
tests/      unit tests
scripts/    helper scripts
config/     hand-curated failure labels
docs/       EDA notes and design decisions
data/       to be downloaded data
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