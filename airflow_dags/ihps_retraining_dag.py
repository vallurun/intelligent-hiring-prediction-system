
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator

default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
}

with DAG(
    "ihps_retraining",
    default_args=default_args,
    description="Retrain Intelligent Hiring Prediction System",
    schedule_interval="@weekly",
    start_date=datetime(2024,1,1),
    catchup=False,
    max_active_runs=1
) as dag:

    ingest = BashOperator(
        task_id="ingest",
        bash_command="python -m ihps.data_ingest"
    )

    train = BashOperator(
        task_id="train",
        bash_command="python -m ihps.train --train_path data/processed/train.parquet"
    )

    evaluate = BashOperator(
        task_id="evaluate",
        bash_command="python -m ihps.evaluate --val_path artifacts/val_predictions.parquet"
    )

    ingest >> train >> evaluate
