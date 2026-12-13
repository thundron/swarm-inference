# Build from the repository root so the lab package is the build context:
#   docker build -f lab/Dockerfile -t swarm-layer-lab:local .
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends iproute2 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir numpy==2.2.6

ENV OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY lab ./lab

CMD ["python", "-m", "lab.worker"]
