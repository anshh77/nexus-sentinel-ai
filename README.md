# NEXUS SENTINEL AI
### Explainable anomaly detection + data-drift intelligence for multivariate sensor streams

> An applied AIML project that does more than flag an outlier: it scores unusual events, explains which signals contributed most, checks whether incoming data has drifted, and creates an incident report.

NEXUS SENTINEL AI is a local-first ML prototype for monitoring industrial/IoT-style telemetry. It uses an Isolation Forest trained on baseline behaviour, robust feature scaling, per-event feature deviation explanations, and Population Stability Index (PSI) drift checks.

## Why this project stands out

Most beginner ML projects stop at `model.fit()` and show an accuracy score. This project demonstrates an end-to-end ML workflow:

- **Unsupervised learning:** no anomaly labels are needed to train the detector.
- **Explainability:** each flagged event gets a ranked list of signals that look unusual compared with the training baseline.
- **Data-drift monitoring:** compares a reference window with incoming data using PSI.
- **Synthetic incident lab:** generates realistic normal patterns plus several distinct fault modes for repeatable demos.
- **Operational output:** CLI predictions, JSON incident reports, model persistence, tests, and an interactive Streamlit dashboard.

This is a portfolio prototype, not a certified safety-monitoring product. Feature contributions are diagnostic heuristics, not causal proof.

## Architecture

```text
Synthetic / CSV telemetry
          |
          v
Validation + robust scaling
          |
          v
Isolation Forest (unsupervised)
          |
          +------> anomaly score + alert threshold
          |
          +------> feature deviation ranking (explanation)
          |
          +------> PSI reference-vs-live drift report
          |
          v
JSON incident report / Streamlit dashboard
```

## Demo capabilities

The included synthetic dataset contains:
- Normal operating behaviour
- Temperature spikes
- Vibration bursts
- Pressure drops
- Gradual sensor drift

The demo deliberately separates baseline and incident rows so the dashboard can illustrate how the system behaves. The model itself is trained only on baseline data.

## Quick start

Python 3.10+ recommended.

```bash
git clone https://github.com/YOUR_USERNAME/nexus-sentinel-ai.git
cd nexus-sentinel-ai

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python -m nexus_sentinel.demo --output data/demo_telemetry.csv
python -m nexus_sentinel.cli train --data data/demo_telemetry.csv --model artifacts/sentinel.joblib
python -m nexus_sentinel.cli score --data data/demo_telemetry.csv --model artifacts/sentinel.joblib --output reports/incidents.json
python -m streamlit run app.py
```

Open the local Streamlit URL shown in the terminal.

## Use your own CSV

Your CSV must contain numeric feature columns. The project expects a time column optionally named `timestamp`; it is ignored during model training. If your data contains a `scenario` column, it is treated as metadata and excluded from training.

Example:

```bash
python -m nexus_sentinel.cli train --data your_sensor_data.csv --model artifacts/custom.joblib
python -m nexus_sentinel.cli score --data new_sensor_data.csv --model artifacts/custom.joblib --output reports/custom_report.json
```

**Important:** Train on a clean baseline dataset where possible. If the training file contains many faults, the detector may learn that faulty behaviour is normal.

## Run tests

```bash
python -m unittest discover -s tests -v
```

## Project structure

```text
nexus-sentinel-ai/
├── app.py
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── nexus_sentinel/
│   ├── __init__.py
│   ├── detector.py
│   ├── explain.py
│   ├── drift.py
│   ├── reporting.py
│   ├── demo.py
│   └── cli.py
└── tests/
    ├── test_detector.py
    └── test_drift.py
```

## Model notes

- Algorithm: `sklearn.ensemble.IsolationForest`
- Preprocessing: `sklearn.preprocessing.RobustScaler`
- Anomaly score: negative `decision_function` (higher means more unusual in this project)
- Explanations: robust z-score deviations against the training reference median and IQR
- Drift: PSI computed feature-by-feature with quantile bins

The explanation module is intentionally transparent and lightweight. For rigorous feature attribution, consider validating against SHAP or a domain-specific causal model.

## Limitations & responsible use

- Synthetic data is for demonstration, not evidence of real-world performance.
- Anomaly detection can produce false positives and false negatives.
- Thresholds depend on the baseline and contamination setting.
- Do not connect this prototype to machinery controls or use it as the sole basis for safety-critical decisions.
- Review alerts with a domain expert before taking action.

## Roadmap

- Add streaming ingestion (Kafka/MQTT)
- Add model/version registry and experiment tracking
- Add SHAP-based explanations and alert feedback
- Add multivariate time-series forecasting residuals
- Add role-based deployment and audit logging

## Author

Built as an AIML portfolio project. Replace this section with your name, GitHub profile, and a short description of what you personally implemented and learned.
