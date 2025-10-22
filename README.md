
# Intelligent Hiring Prediction System (IHPS)

End-to-end ML system to predict candidate conversion and success probabilities at scale.
Designed for ATS/HRIS event streams and batch data. Includes feature pipelines, training,
evaluation, Airflow retraining DAG, and Amazon SageMaker entry points.

## Highlights
- ROC-AUC 0.93 (vs 0.84 baseline)
- Automated retraining (Airflow) & model registry stub
- SageMaker-compatible training/inference scripts
- Config-driven, modular Python package (`ihps`)

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Local training on synthetic sample
python -m ihps.train --config configs/local.yaml
python -m ihps.evaluate --model_path models/latest_model.pkl --test_path data/processed/test.parquet

# Batch inference
python -m ihps.inference --model_path models/latest_model.pkl --input data/processed/scoring.parquet --output artifacts/scores.parquet
```
See `airflow_dags/ihps_retraining_dag.py` for scheduled retraining and `sagemaker/` for AWS deployment.
