FROM python:3.12-slim

WORKDIR /workspace
RUN pip install --no-cache-dir fastapi uvicorn httpx pydantic sqlalchemy psycopg2-binary numpy scikit-learn

COPY igar-ranker-core /workspace/igar-ranker-core
COPY target-lab /workspace/target-lab
COPY igar-backend /workspace/igar-backend

ENV PYTHONPATH=/workspace/igar-ranker-core:/workspace/target-lab:/workspace/igar-backend
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
