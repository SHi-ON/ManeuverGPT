"""Execute J-turns in CARLA with the authors' JTurnManeuver, in synchronous mode.

Vehicle (Dodge Charger 2020), spawn point (100) and physics setting are those of
drive.py. The maneuver clock is the simulated time in steps of 1/60 s, so that a
phase of 3.0 s lasts 3.0 s in the simulator, as in the recorded logs.
"""

import argparse
import json
import pathlib
import random
import sys
import types

import carla

HERE = pathlib.Path(__file__).resolve().parent
CARLA_DIR = HERE.parents[1] / 'src' / 'maneuvergpt' / 'carla'
sys.path.insert(0, str(CARLA_DIR))
sys.path.insert(0, str(HERE))

from common.config import ManeuverParameters  # noqa: E402
from maneuvers import JTurnManeuver  # noqa: E402
from recount_logs import run_metrics  # noqa: E402
from with_carla_fix import add_missing_method  # noqa: E402


def random_maneuver(rng):
    """Draw every value from the range that the authors' prompt allows (no LLM)."""

    def pick(low, high, inc):
        return round(low + inc * rng.randint(0, round((high - low) / inc)), 3)

    def phase(throttle, steer, reverse, brake, duration):
        return {'throttle': throttle, 'steering_angle': steer, 'reverse': reverse, 'brake': brake, 'duration': duration}

    return {
        'phase_1': phase(pick(0.8, 1.0, 0.1), pick(-0.2, 0.2, 0.1), True, 0.0, pick(2.4, 3.6, 0.3)),
        'phase_2': phase(pick(0.6, 0.8, 0.1), pick(0.8, 1.0, 0.1), True, 0.0, pick(0.3, 0.9, 0.3)),
        'phase_3': phase(pick(0.8, 1.0, 0.1), pick(-0.6, -0.4, 0.1), False, 0.0, pick(0.3, 0.6, 0.3)),
        'phase_4': phase(pick(0.4, 0.6, 0.1), pick(-0.2, 0.2, 0.1), False, 0.0, pick(0.9, 1.5, 0.3)),
        'phase_5': phase(0.0, 0.0, False, pick(0.8, 1.0, 0.1), 0.0),
    }


def run_once(world, params, out, name, dt):
    """One J-turn from the spawn point; returns the metrics of its CSV file."""
    blueprint = world.get_blueprint_library().find('vehicle.dodge.charger_2020')
    vehicle = world.spawn_actor(blueprint, world.get_map().get_spawn_points()[100])
    hits = []
    sensor = None
    try:
        physics = vehicle.get_physics_control()
        physics.use_sweep_wheel_collision = True
        vehicle.apply_physics_control(physics)
        sensor = world.spawn_actor(world.get_blueprint_library().find('sensor.other.collision'), carla.Transform(), attach_to=vehicle)
        sensor.listen(lambda event: hits.append(event.other_actor.type_id))
        world.tick()
        maneuver = JTurnManeuver(types.SimpleNamespace(player=vehicle), ManeuverParameters.model_validate(params), base_dir=out / name)
        step = 0
        maneuver.start(0)
        while maneuver.update(round(1000 * step * dt)):
            world.tick()
            step += 1
        maneuver.save_trajectory()
    finally:
        if sensor is not None:
            sensor.stop()
            sensor.destroy()
        vehicle.destroy()
        world.tick()
    csv = next((out / name).glob('*.csv'))
    return {'run': name, **run_metrics(csv), 'collisions': len(hits), 'hit': hits[0] if hits else ''}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maneuver', type=pathlib.Path)
    parser.add_argument('--example', action='store_true', help='use the example of common/config.py')
    parser.add_argument('--fps', type=float, default=60.0, help='simulator frames per simulated second')
    parser.add_argument('--random', action='store_true', help='draw maneuvers from the ranges of the prompt')
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--label', required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()

    client = carla.Client('localhost', 2000)
    client.set_timeout(120.0)
    world = client.get_world()
    print(f'[sim] server {client.get_server_version()}, client {client.get_client_version()}, map {world.get_map().name}')
    add_missing_method()
    old = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 1.0 / args.fps
    settings.no_rendering_mode = True
    world.apply_settings(settings)
    rng = random.Random(args.seed)
    rows = []
    try:
        for i in range(args.runs):
            if args.random:
                params = random_maneuver(rng)
            elif args.example:
                params = ManeuverParameters.model_config['json_schema_extra']['example']
            else:
                params = json.loads(args.maneuver.read_text())
            row = run_once(world, params, args.out, f'{args.label}_{i:02d}', 1.0 / args.fps)
            row['params'] = params
            rows.append(row)
            print(f'[sim] {row["run"]}: {row["duration_s"]:.2f} s, angle error {row["angle_error_deg"]:.2f} deg, peak yaw rate {row["peak_yaw_rate_dps"]:.0f} deg/s, max speed {row["max_speed_mps"]:.1f} m/s, collisions {row["collisions"]}, time ratio {row["sim_time_ratio"]:.2f}')
    finally:
        world.apply_settings(old)
    good = sum(r['angle_error_deg'] <= 10 for r in rows)
    print(f'[sim] {args.label}: angle error <= 10 deg in {good}/{len(rows)}')
    (args.out / f'{args.label}.json').write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
