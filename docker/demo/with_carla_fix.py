"""Run one of the authors' scripts unchanged after one repair of the CARLA API.

maneuvers.py calls vehicle.current_angular_velocity(), which is not in the CARLA
API (sources of 0.9.13 to 0.9.16 checked); the method is called get_angular_velocity() (deg/s). Without the name
every maneuver stops at its first step.

usage: python with_carla_fix.py <script.py> [arguments of the script]
"""

import pathlib
import runpy
import sys

import carla


def add_missing_method():
    if not hasattr(carla.Vehicle, 'current_angular_velocity'):
        carla.Vehicle.current_angular_velocity = carla.Vehicle.get_angular_velocity


if __name__ == '__main__':
    add_missing_method()
    script = pathlib.Path(sys.argv[1]).resolve()
    sys.argv = [str(script)] + sys.argv[2:]
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script), run_name='__main__')
