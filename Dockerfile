# ManeuverGPT client image (agents, Redis, CARLA client, log analysis), CPU only.
#
#   docker build -t maneuvergpt:demo .
#
# 1. Recorded logs and the agent chain with scripted answers (no simulator, no GPU, no LLM key):
#   docker run --rm maneuvergpt:demo
# 2. The same plus the J-turns in CARLA 0.9.14 (public image, 9.2 GB download, NVIDIA GPU):
#   bash docker/run_carla_demo.sh results
FROM python:3.10-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends redis-server libomp5 libgomp1 libjpeg62-turbo libtiff6 fonts-dejavu-core procps \
 && rm -rf /var/lib/apt/lists/*

# Package versions as "uv sync" would have picked them when the paper was finished
# (31 July 2025): CARLA client 0.9.15 is the first one with Python 3.10 wheels.
RUN pip install --no-cache-dir uv==0.8.4
RUN uv pip install --system --no-cache --exclude-newer 2025-08-01 \
      carla==0.9.15 pygame redis "pydantic>=2"
RUN uv pip install --system --no-cache --exclude-newer 2025-08-01 \
      openai crewai langchain-openai tqdm
RUN uv pip install --system --no-cache --exclude-newer 2025-08-01 \
      pandas matplotlib scipy seaborn

# drive.py looks up a monospace font with fc-list
RUN apt-get update && apt-get install -y --no-install-recommends fontconfig && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home demo
COPY --chown=demo:demo . /opt/ManeuverGPT
ENV SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy MPLBACKEND=Agg \
    PYTHONUNBUFFERED=1 OTEL_SDK_DISABLED=true CREWAI_DISABLE_TELEMETRY=true
WORKDIR /opt/ManeuverGPT
USER demo
CMD ["bash", "docker/demo/run_demo.sh"]
