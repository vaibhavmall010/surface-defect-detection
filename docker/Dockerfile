FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System deps for pillow and matplotlib.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY src ./src
COPY api ./api
COPY scripts ./scripts

EXPOSE 8000

# The service trains a synthetic-data model on first startup if none is present,
# so the container is demonstrable without mounting a trained artifact.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
