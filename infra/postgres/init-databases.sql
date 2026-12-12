-- Initialize isolated databases on the shared local PostgreSQL instance.
-- Default database `evograph_checkpoints` is created via POSTGRES_DB for LangGraph state.
CREATE DATABASE mlflow_db;
CREATE DATABASE langfuse_db;
