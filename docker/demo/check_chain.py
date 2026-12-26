"""Check what went through the agent chain, and what the schema refuses."""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'src' / 'maneuvergpt' / 'carla'))

from common.config import ManeuverParameters  # noqa: E402
from pydantic import ValidationError  # noqa: E402


def refused(path):
    try:
        ManeuverParameters.model_validate_json(path.read_text())
    except ValidationError as error:
        return error.error_count()
    return 0


def main():
    sent, queued, requests, logs = (pathlib.Path(a) for a in sys.argv[1:5])
    roles = [json.loads(line)['role'] for line in requests.read_text().splitlines()] if requests.exists() else []
    print(f'[demo] D: requests to the scripted server: {roles}')
    try:
        same = ManeuverParameters.model_validate_json(queued.read_text()) == ManeuverParameters.model_validate_json(sent.read_text())
    except ValidationError as error:
        print(f'[demo] D: queued text is no valid maneuver: {error.error_count()} errors')
        same = False
    print(f'[demo] D: maneuver in Redis equals the scripted one after three agents: {same}')
    bad = [logs / 'generated_maneuvers' / 'raw_maneuver.json', logs / 'validated_maneuvers' / 'validated_maneuver.json']
    counts = [refused(p) for p in bad]
    for path, count in zip(bad, counts):
        print(f'[demo] D: schema on {path.name}: {count} values out of range')
    return 0 if same and all(counts) and roles == ['enricher', 'driver', 'validator'] else 1


if __name__ == '__main__':
    sys.exit(main())
