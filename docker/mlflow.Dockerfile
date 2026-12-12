FROM ghcr.io/mlflow/mlflow:v2.17.2

# Official MLflow image omits PostgreSQL DBAPI driver; install psycopg2-binary for mlflow_db.
RUN pip install --no-cache-dir psycopg2-binary
