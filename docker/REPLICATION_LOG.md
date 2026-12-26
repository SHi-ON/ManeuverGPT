---
venue: IROS
year: 2025
repo: SHi-ON__ManeuverGPT
url: https://github.com/SHi-ON/ManeuverGPT
commit: c6ac287
paper: ManeuverGPT Agentic Control for Safe Autonomous Stunt Maneuvers
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/ (run_carla_demo.sh, demo/)
base_image: python:3.10-slim-bookworm (client), carlasim/carla:0.9.14 (simulator, public image)
gpu_required: optional
data: "bundled (99 recorded J-turns, 3 maneuver files); simulator image downloaded (9.2 GB compressed)"
demo: Recount of the recorded J-turns, agent chain with scripted answers, and the recorded maneuver executed in CARLA 0.9.14
run_command: docker build -t maneuvergpt:demo . && bash docker/run_carla_demo.sh results
result: partial
result_detail: "No LLM used (scripted answers). Three of four criteria met; not met: 59/99 recorded J-turns are within 10 deg (59.6 %; Table I: 86 %, which may count something else or come from other runs). Fig. 3 recounted from the logs (peak 206 deg/s at 3.70 s); recorded maneuver in CARLA 0.9.14 within 10 deg in 10/10 runs (error 6.4 deg); agent chain to Redis and drive.py works with one repair"
fixes: "current_angular_velocity() does not exist in CARLA, mapped to get_angular_velocity(); package versions of July 2025 pinned; J-turn clock tied to simulated time in the 10-run test; scripted local server instead of the paid LLM; headless SDL and a font package"
image_size: 1.09 GB (client); 21.2 GB (CARLA, removed afterwards)
build_minutes: 11
work_minutes: 35
date: "2026-12-25"
---

## Summary

ManeuverGPT lets three LLM agents write the parameters of a J-turn (reverse, spin, drive on), executed in CARLA. The paid LLM was **not used**, so the paper's central claim, how well the agents choose parameters, is **not tested**. What was done:

- **Recount of recorded values (not a new experiment).** The 99 J-turns in the repository reproduce Fig. 3. They do not give the success rate of Table I: 59.6 % within 10°, paper 86 %. This is no evidence against the table (see "Recorded logs against the paper").
- **New physics runs.** The one valid recorded maneuver, in CARLA 0.9.14: 10 of 10 within 10°.
- **Agent chain with scripted answers.** Works from the orchestrator through Redis to `drive.py`, after one repair.

Of the four criteria, written before the first run and not changed, the one on Table I is not met. The first version of the demo ended with `FAIL` for this reason. The present one prints each criterion with the same limits, and its exit code covers only the working parts (`STRICT=1` asks for all).

## Repository

Python, v1.5.0, one branch, no Dockerfile. One issue (#1, "how to make a J-turn"), answered by the authors. The paper used is `ManeuverGPT.pdf` of the repository (31 July 2025), newer than the only arXiv version (v1). The logs are from 28/29 July 2025, two days before that PDF. The arXiv paper was submitted in March, so Tables I and II may come from earlier runs that are not in the repository.

The tests used the tag `v1.5.0` (5de3960). The history of `main` was rewritten since then; its head `c6ac287` has exactly the same files.

## Steps

1. Read paper, code, history, issue and releases. Values of Fig. 3 read from its pixels.
2. Wrote the criterion (`CRITERION.txt`, 06:50, before any average or run):
   - A: the authors' `analyze_velocity.py` on the logs gives six checkpoints of Fig. 3.
   - B: share of recorded runs with angle error ≤ 10° within ±7 points of 86 %.
   - C: recorded maneuver in CARLA: ≤ 10° in at least 8 of 10 runs.
   - D: scripted maneuver passes the three agents, Redis and `drive.py`; the schema refuses the two out-of-range files.
3. Client image with the package versions of 31 July 2025 (CARLA client 0.9.15, the first with a Python 3.10 wheel; it warns about the 0.9.14 server but works).
4. CARLA 0.9.14 from the public Docker image, no account or form, 9.18 GB compressed. `-nullrhi` (no GPU) is enough for the physics; `drive.py` was run with `-RenderOffScreen` on the GPU because it opens a camera.
5. `drive.py` as released stops each maneuver at its first step: `Invalid phase key 'phase_1': 'Vehicle' object has no attribute 'current_angular_velocity'`. CARLA's name is `get_angular_velocity()`; the sources of CARLA 0.9.13 to 0.9.16 have no `current_angular_velocity`. `with_carla_fix.py` adds the missing name; no upstream file is edited.
6. First full run: `drive.py` found no font in our image (`IndexError` in `HUD`), so D failed. `fontconfig` added, demo repeated twice, criterion unchanged.

## Result

Two full runs gave the same verdicts (output of the first version of the demo):

```
[demo] A Fig. 3 peak_yaw_rate_dps: recount 206.05, figure 206.00 +-5.0: ok
[demo] A Fig. 3 peak_yaw_rate_time_s: recount 3.70, figure 3.70 +-0.05: ok
[demo] A Fig. 3 min_vx_mps: recount -11.89, figure -12.00 +-0.6: ok
[demo] A Fig. 3 final_vx_mps: recount 9.08, figure 9.10 +-0.6: ok
[demo] A Fig. 3 peak_vy_mps: recount 9.25, figure 9.10 +-0.6: ok
[demo] A Fig. 3 end_time_s: recount 5.14, figure 5.14 +-0.03: ok
[demo] B recorded runs: 99, angle error <= 10 deg: 59 = 59.6 % (Table I: 86 %): DIFFERS
[demo] D: maneuver in Redis equals the scripted one after three agents: True
[demo] D: files saved by drive.py: 1
[demo] C: 10/10 within 10 deg (needed: 8 of 10)
[demo] RESULT: FAIL
```

**Recorded logs against the paper** (recount)

| Quantity | Paper | 99 recorded logs |
| --- | --- | --- |
| ≤ 10°, all | 86 % (Table I) | 59.6 % |
| ≤ 10°, first 60 | 83.3 % | 50.0 % |
| ≤ 10°, the rest | 90.0 % (last 40) | 74.4 % (last 39) |
| ≤ 7° / ≤ 3°, multi-agent | 76 % / 31 % (Fig. 4 text) | 36.4 % / 18.2 % |
| Angle error mean / median (sedan) | 9.09° / 5.35° (Table II) | 24.63° / 7.80° |

Why this is no evidence against Table I:

- The logs were recorded on 28/29 July 2025, after the arXiv version of March 2025. The tables may come from earlier runs.
- Table I counts parameter sets as "implemented" (86) and "rejected" (14). The text defines success as an angle error below 10°. If the table counts accepted parameter sets, it cannot be compared with the angle in the logs.
- The logs look like repetitions of nearly one maneuver: the 34 fast runs all have a maximum speed between 12.9 and 13.1 m/s. The large errors go together with a slow simulator (below).

**New runs in CARLA 0.9.14** (Dodge Charger 2020, spawn point 100, which is where the logs start)

| Maneuver | How | Within 10° | Angle error |
| --- | --- | --- | --- |
| recorded JSON | simulated-time clock, 60 frames/s | 10/10 in each of 5 sessions | mostly 6.39° (4.56° to 8.88°) |
| recorded JSON | repaired `drive.py`, asynchronous, about 60 frames/s | 6/6 | 4.1° to 6.9° |
| recorded JSON | the same, second session | 3/3 | 4.8° to 6.5° |
| recorded JSON | repaired `drive.py --sync` (command of the README) | 0/5 in two sessions | 31.7° to 156.2° |
| recorded JSON | repaired `drive.py`, phases on simulated time (see below) | 5/5 | 3.5° to 7.6° |
| recorded JSON | the same with `--sync` | 5/5 | 6.4° once, 7.0° four times |
| example in `config.py` | simulated-time clock, 60 frames/s | 5/5 | 1.86° |
| 60 random draws from the prompt's ranges, no LLM | simulated-time clock, 60 frames/s | 2/60 | 32 of the 60 had a collision |

The random draws show that the ranges in the prompt do not by themselves make a good J-turn. The recorded maneuver and the example in the code do.

**The frame rate of the simulator matters.** The maneuver runs on the wall clock, while CARLA's default settings compute at most 0.1 s of physics per frame (`max_substeps` 10, `max_substep_delta_time` 0.01, from the CARLA 0.9.14 documentation and read from the server; the released code does not change them). Below 10 frames/s the car therefore gets less simulated time than the maneuver assumes.

| Frames/s | Recorded logs within 10° | New runs, recorded JSON | New runs, `config.py` example |
| --- | --- | --- | --- |
| 20 or more | 33/34 | 5/5 at 20 and at 30 | 5/5 at 20 and at 30 |
| 10 to 12 | 21/31 | 5/5 at 10 | 5/5 at 10 |
| 8 to 10 | 5/25 | 0/5 at 8 (13.8°) | 0/5 at 8 (22.5°) |
| below 8 | 0/9 | 0/5 at 5 (118°) and at 2 (167°) | 0/5 at 5 (137°) and at 2 (170°) |

The recorded logs show the limit themselves. The simulated time that one frame covers (distance divided by speed) grows to 0.10 s and stays there (longest: 0.108 s), also when the frame took longer. In the five recorded runs between 3 and 8 frames/s the car moved for only 31 % to 75 % of the time that the maneuver assumed.

So many failures in the recorded logs go together with a slow simulator. This is a correlation: the logs do not store the maneuver parameters, so a difference in parameters cannot be excluded.

**A tested change to the clock.** In `drive.py` the three calls `pygame.time.get_ticks()` around `JTurnManeuver` were replaced by the simulated time of the world snapshot, `round(1000 * world.world.get_snapshot().timestamp.elapsed_seconds)`. All runs use the recorded JSON and the repaired `current_angular_velocity`. The simulator was slowed down by giving its container less CPU time.

| `drive.py` | Normal speed | Slowed, 10 to 15 frames/s | Slowed more, 5 to 7.5 frames/s |
| --- | --- | --- | --- |
| wall clock, asynchronous | 3/3 | 3/4 | 0/4 (75° to 175°) |
| wall clock, `--sync` | 0/3 | not run | not run |
| simulated clock, asynchronous | 5/5 | 3/4 | 0/4 (26° to 55°) |
| simulated clock, `--sync` | 5/5 | 4/4 | 4/4 |

Only the simulated clock together with `--sync` works at every speed, because the step is then fixed at 0.05 s. These 13 runs are nearly identical (6.4° or 7.0°), so they are one repeated result. The frames/s in the table are those of the asynchronous runs.

## How to reproduce

```bash
git clone -b osrr-docker https://github.com/OpenSourceRoboticsRepos/SHi-ON__ManeuverGPT.git
cd SHi-ON__ManeuverGPT
docker build -t maneuvergpt:demo .
# recount and agent chain, no GPU, no simulator
docker run --rm maneuvergpt:demo
# everything, with CARLA 0.9.14 (9.2 GB download, NVIDIA GPU)
bash docker/run_carla_demo.sh results
```

The tables for frame rate and random draws come from `docker/demo/jturn_sim.py` with `--fps`, `--example` and `--random --runs 60 --seed 1`, against a server started with `-nullrhi -nosound`.

## Limitations / notes

- **Not tested:** the LLM agents themselves, single against multi agent (Fig. 4), sedan against sports coupe (Table II, Fig. 5) and learning over batches (Fig. 6). The code allows only the Dodge Charger 2020.
- **Findings in the released code:**
  - `maneuvers.py:199` calls `current_angular_velocity()`, which CARLA does not have (sources of 0.9.13 to 0.9.16 checked). The line came in on 19 July 2025, together with the column `yaw_rate`. The logs of 28/29 July do contain yaw rates, so the authors probably ran a different local version (not confirmed).
  - The commands `python -m maneuvergpt.carla...` of the README stop with `No module named` (`maneuvergpt` after `uv sync`, `common` when started from `src`). Starting the files by their path, as in the answer to issue #1, works.
  - `maneuvers.py --mode offline` gives a `carla.World` to `JTurnManeuver`, which needs an object with `.player`: `'World' object has no attribute 'player'`, repeated without end. It also asks for Redis. With this name supplied from outside, the maneuver stays in phase 1 at 0.00 s (1468 steps), because the loop passes the same `current_time` at every step. The same file does run through `redis-cli -x rpush maneuver_queue < file.json` and `drive.py --mode online`.
  - `drive.py --sync` advances 0.05 s per frame at up to 60 frames/s while the phases use the wall clock: about 3 simulated seconds per maneuver second (measured 2.9 to 3.1). The README has `--sync`; `args.txt` and the authors' answer in issue #1 do not, and without it the maneuver works.
  - `success_metrics.py`, `s_m.py` and `angle_plots.py` take the heading from the column `pitch`. That was right until commit `f0999d9` (19 July 2025) put yaw and pitch in their own columns. Run on the 99 logs (`s_m.py` and `angle_plots.py` with the Firefox export replaced by a stub), `s_m.py` prints an angle error of 180°, and `success_metrics.py` finds a heading change of 0.02° on average. For logs recorded before that commit the scripts are right.
  - `logs/validated_maneuvers/validated_maneuver.json` has steering values of ±30 and 15, which the present schema (−1 to 1) refuses. It is identical to `raw_maneuver.json`.
  - In `orchestrator.py` the driver's task text contains the word `None` where the enriched query should be, because `enrich_query_task.output` is read before the task runs. The query does arrive as context, but the allowed ranges reach the driver only if the enricher repeats them.
  - No simulator result goes back to the agents, so the feedback loop of Algorithm 1 is not in the release.
- **Paper text:** the 46 % gain "in optimal execution rate" matches the 7° threshold (76 % against 52 %), not the optimal 3° one (31 % against 18 %, 72 %). The text says v_x rises to about 15 m/s and returns to 12 m/s; Fig. 3 shows −12 and 9 m/s. Table II gives an execution time of 264 s; the recorded J-turns take 5.3 s.
- The maneuver behind the fast recorded runs (13.1 m/s, 230°/s) was not identified. The recorded JSON reaches 17.6 m/s; nine variants with phase-1 throttle 0.8 reach 12.3 to 12.6 m/s.

## Reviewer note (2026-12-25)

- **Recounted with a second, separate script from the 99 recorded files:** 59 within 10° (30 of the first 60, 29 of the other 39), 36 within 7°, 18 within 3°, mean error 24.63°, median 7.80°. By frame rate: 33/34 at 20 or more, 21/31 at 10 to 12, 5/25 at 8 to 10, 0/9 below 8. Same as above.
- **The simulator runs** were read in the raw console logs. With the simulated-time clock most runs are identical (6.39°), so "10 of 10" is one deterministic result repeated, not ten independent ones.
- `partial` stays: the agents with a language model, the subject of the paper, were not run, and criterion B was not met.
