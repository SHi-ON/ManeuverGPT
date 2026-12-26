#!/usr/bin/env bash
# Demo inside the client image. Without a CARLA server on localhost:2000 it does
# the recount (A, B) and the agent chain with scripted answers up to Redis (D).
# With WITH_CARLA=1 it also drives the J-turns (C, end of D).
#
# Every criterion is printed with the limit fixed before the first run. The exit
# code covers the parts that work (A, C, D); STRICT=1 also asks for B, which
# compares the recorded J-turns with Table I and is not met.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
CARLA_DIR=$ROOT/src/maneuvergpt/carla
MANEUVER=$CARLA_DIR/logs/generated_maneuvers/maneuver_20250130_164856_0.json
OUT=${OUT_DIR:-$(mktemp -d)}
mkdir -p "$OUT"
echo "[demo] results in $OUT"
A=met B=met C="not run (needs CARLA)" D=met

echo "[demo] --- A, B: recount of the 99 recorded J-turns (July 2025), no new experiment"
mkdir -p "$OUT/recount/src/maneuvergpt/carla/logs"
cp -R "$CARLA_DIR/logs/j_turn" "$OUT/recount/src/maneuvergpt/carla/logs/"
(cd "$OUT/recount" && python "$CARLA_DIR/scripts/analyze_velocity.py" >"$OUT/analyze_velocity.log" 2>&1) || tail -3 "$OUT/analyze_velocity.log"
python "$HERE/recount_logs.py" "$CARLA_DIR/logs/j_turn" "$OUT/recount/aggregated_data.csv" "$OUT"
passed() { python -c "import json,sys; sys.exit(not json.load(open(sys.argv[1]))[sys.argv[2]])" "$OUT/recount.json" "$1"; }
passed A || A="NOT met"
passed B || B="NOT met"

echo "[demo] --- D: agent chain with SCRIPTED answers (no LLM)"
redis-server --save "" --dir "$OUT" --port 6379 >"$OUT/redis.log" 2>&1 &
redis_pid=$!
python "$HERE/scripted_llm.py" --maneuver "$MANEUVER" --record "$OUT/llm_requests.jsonl" >"$OUT/scripted_llm.log" 2>&1 &
llm_pid=$!
trap 'kill $redis_pid $llm_pid 2>/dev/null' EXIT
sleep 3
export OPENAI_API_KEY=scripted-no-key OPENAI_API_BASE=http://127.0.0.1:8011/v1 OPENAI_BASE_URL=http://127.0.0.1:8011/v1
(cd "$CARLA_DIR" && timeout 300 python orchestrator.py --mode online --iterations 1 --redis_queue maneuver_queue \
  --user_input "Generate a safe J-turn in an open lot" --output_dir "$OUT/maneuver_outputs" >"$OUT/orchestrator.log" 2>&1)
queued=$(redis-cli llen maneuver_queue)
redis-cli lindex maneuver_queue 0 >"$OUT/queued_maneuver.json"
python "$HERE/check_chain.py" "$MANEUVER" "$OUT/queued_maneuver.json" "$OUT/llm_requests.jsonl" "$CARLA_DIR/logs" || D="NOT met"
echo "[demo] maneuvers in the Redis queue: $queued"

if [ "${WITH_CARLA:-0}" = 1 ]; then
  echo "[demo] --- D (end): drive.py takes the maneuver from Redis and executes it in CARLA"
  mkdir -p "$OUT/drive" && cd "$OUT/drive" || exit 1
  timeout -s INT "${DRIVE_SECONDS:-25}" python "$HERE/with_carla_fix.py" "$CARLA_DIR/drive.py" --mode online --redis_queue maneuver_queue --res 320x180 >"$OUT/drive.log" 2>&1
  saved=$(find "$OUT/drive/logs" -name 'j_turn_*.csv' 2>/dev/null | wc -l)
  echo "[demo] D: files saved by drive.py: $saved"
  [ "$saved" -ge 1 ] || D="NOT met"
  echo "[demo] --- C: the recorded maneuver, 10 runs, simulated time in steps of 1/60 s (nearly identical runs: one result, repeated)"
  python "$HERE/jturn_sim.py" --maneuver "$MANEUVER" --runs 10 --label recorded --out "$OUT/sim" | tee "$OUT/sim_recorded.log"
  C=met
  python -c "import json,sys; r=json.load(open(sys.argv[1])); g=sum(x['angle_error_deg']<=10 for x in r); print(f'[demo] C: {g}/{len(r)} within 10 deg (needed: 8 of 10)'); sys.exit(g<8 or len(r)<10)" "$OUT/sim/recorded.json" || C="NOT met"
else
  D="$D (up to Redis; the end needs CARLA)"
fi

echo "[demo] criterion A (Fig. 3 from the recorded logs): $A"
echo "[demo] criterion B (Table I, 86 % +-7 points, from the recorded logs): $B"
echo "[demo] criterion C (recorded maneuver in CARLA, 8 of 10 within 10 deg): $C"
echo "[demo] criterion D (agent chain with scripted answers): $D"
bad=0
for state in "$A" "$C" "$D"; do case "$state" in "NOT met"*) bad=1 ;; esac; done
if [ "${STRICT:-0}" = 1 ]; then
  for state in "$B" "$C"; do [ "$state" = met ] || bad=1; done
  echo "[demo] exit code $bad (STRICT=1: all criteria)"
else
  echo "[demo] exit code $bad (working parts only: A, C, D; STRICT=1 asks for all)"
fi
exit $bad
