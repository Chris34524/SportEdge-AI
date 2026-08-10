# SportEdge AI

Plataforma de datos y machine learning para análisis y predicción probabilística de partidos de fútbol.

## Stack inicial

- Python 3.12
- uv
- FastAPI
- PostgreSQL
- Redis
- MinIO
- SQLAlchemy
- Alembic
- Polars
- DuckDB
- PyArrow
- Pytest

## Arquitectura de datos

```text
Sources
   ↓
Bronze
   ↓
Silver
   ↓
Gold
   ↓
Machine Learning

##Estado

Fase actual:

DATA-01 — Inicialización de plataforma de datos
