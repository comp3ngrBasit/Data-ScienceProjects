FROM apache/airflow:2.10.4-python3.12
USER root
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
USER airflow
COPY backend/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r /tmp/requirements.txt
COPY --chown=airflow backend /app/backend
COPY --chown=airflow data /app/data
COPY --chown=airflow artifacts /app/artifacts
ENV PYTHONPATH=/app/backend
