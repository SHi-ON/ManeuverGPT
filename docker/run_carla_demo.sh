#!/usr/bin/env bash
# Full demo: CARLA 0.9.14 (public image) in one container, the client in another.
#   docker build -t maneuvergpt:demo . && bash docker/run_carla_demo.sh [folder for results]
# STRICT=1 asks for all criteria. DOCKER_LIMITS, for example "--cpus=3 --memory=24g", is given to both containers.
set -u
IMAGE=${IMAGE:-maneuvergpt:demo}
NAME=${NAME:-maneuvergpt}
SERVER_ARGS=${SERVER_ARGS:--RenderOffScreen -nosound -quality-level=Low}
read -r -a limits <<<"${DOCKER_LIMITS:-}"
RESULTS=$(mkdir -p "${1:-results}" && cd "${1:-results}" && pwd) || exit 1
chmod 777 "$RESULTS"
trap 'docker stop -t 5 "${NAME}_sim" >/dev/null 2>&1' EXIT
# shellcheck disable=SC2086
docker run -d --rm --name "${NAME}_sim" ${limits[@]+"${limits[@]}"} --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all carlasim/carla:0.9.14 \
  timeout "${SERVER_SECONDS:-1200}" /bin/bash ./CarlaUE4.sh $SERVER_ARGS >/dev/null || exit 1
client=(docker run --rm --name "$NAME" ${limits[@]+"${limits[@]}"} --network "container:${NAME}_sim" -e NVIDIA_VISIBLE_DEVICES=void)
ready=0
for _ in $(seq 1 30); do
  if "${client[@]}" "$IMAGE" python -c "import carla; c = carla.Client('localhost', 2000); c.set_timeout(5.0); print('[demo] CARLA', c.get_server_version(), c.get_world().get_map().name)" 2>/dev/null; then ready=1; break; fi
  sleep 4
done
[ $ready = 1 ] || { echo "[demo] the CARLA server did not answer"; exit 1; }
"${client[@]}" -e WITH_CARLA=1 -e STRICT="${STRICT:-0}" -e OUT_DIR=/results -v "$RESULTS:/results" "$IMAGE"
