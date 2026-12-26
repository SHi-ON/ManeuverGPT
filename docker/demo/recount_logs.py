"""Recount the J-turns recorded in the repository (no new experiment).

Prints the share of recorded runs with an angle error <= 10 deg (Table I) and the
checkpoints of the mean velocity curves of Fig. 3, taken from the file that the
authors' scripts/analyze_velocity.py writes.
"""

import argparse
import json
import pathlib

import numpy as np
import pandas as pd


def run_metrics(path):
    """Metrics of one recorded or new J-turn file, in the units of the paper."""
    df = pd.read_csv(path)
    t = (df.timestamp - df.timestamp.iloc[0]).to_numpy() / 1000.0
    turn = (df.yaw.iloc[-1] - df.yaw.iloc[0]) % 360.0
    turn = min(turn, 360.0 - turn)
    steps = np.hypot(df.x.diff(), df.y.diff())
    speed = np.hypot(df.vx, df.vy).to_numpy()
    travelled = float(steps.sum())
    by_speed = float(np.sum(0.5 * (speed[1:] + speed[:-1]) * np.diff(t)))
    return {
        'file': path.name,
        'samples': len(df),
        'duration_s': float(t[-1]),
        'angle_error_deg': float(180.0 - turn),
        'peak_yaw_rate_dps': float(df.yaw_rate.abs().max()),
        'end_yaw_rate_dps': float(df.yaw_rate.iloc[-1]),
        'max_speed_mps': float(speed.max()),
        'distance_m': travelled,
        # 1.0 when the time stamps run at the speed of the simulated time
        'sim_time_ratio': travelled / by_speed if by_speed > 0 else float('nan'),
        'x0': float(df.x.iloc[0]),
        'y0': float(df.y.iloc[0]),
        **frame_metrics(df),
    }


def frame_metrics(df):
    """Simulator frames per second, and the simulated time that one frame covers.

    Rows that repeat the state of the row before are the same simulator frame.
    The simulated time of a frame is the distance divided by the speed.
    """
    new = df.drop(columns='timestamp').diff().abs().sum(axis=1) > 0
    new.iloc[0] = True
    seconds = (df.timestamp.iloc[-1] - df.timestamp.iloc[0]) / 1000.0
    d = df[new]
    speed = np.hypot(d.vx, d.vy).to_numpy()
    mean_speed = 0.5 * (speed[1:] + speed[:-1])
    moving = mean_speed > 2.0
    step = np.hypot(np.diff(d.x), np.diff(d.y))[moving] / mean_speed[moving]
    return {
        'frames_per_s': float(new.sum() / seconds),
        'max_step_s': float(step.max()) if moving.any() else float('nan'),
    }


def share(errors, limit):
    return 100.0 * float(np.mean(np.asarray(errors) <= limit))


def figure3(path):
    """Checkpoints of Fig. 3 from the CSV written by analyze_velocity.py."""
    d = pd.read_csv(path)
    k = int(d.mean_yaw_rate.idxmax())
    return {
        'peak_yaw_rate_dps': float(d.mean_yaw_rate[k]),
        'peak_yaw_rate_time_s': float(d.time[k]),
        'min_vx_mps': float(d.mean_vx.min()),
        'final_vx_mps': float(d.mean_vx.iloc[-1]),
        'peak_vy_mps': float(d.mean_vy.max()),
        'end_time_s': float(d.time.iloc[-1]),
    }


# value read from the pixels of Fig. 3, tolerance
FIG3 = {
    'peak_yaw_rate_dps': (206.0, 5.0),
    'peak_yaw_rate_time_s': (3.70, 0.05),
    'min_vx_mps': (-12.0, 0.6),
    'final_vx_mps': (9.1, 0.6),
    'peak_vy_mps': (9.1, 0.6),
    'end_time_s': (5.14, 0.03),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', type=pathlib.Path)
    parser.add_argument('aggregated', type=pathlib.Path)
    parser.add_argument('out', type=pathlib.Path)
    args = parser.parse_args()

    ok_a = True
    fig = figure3(args.aggregated)
    for key, (paper, tol) in FIG3.items():
        good = abs(fig[key] - paper) <= tol
        ok_a = ok_a and good
        print(f'[demo] A Fig. 3 {key}: recount {fig[key]:.2f}, figure {paper:.2f} +-{tol}: {"ok" if good else "DIFFERS"}')

    runs = pd.DataFrame([run_metrics(p) for p in sorted(args.logs.glob('*.csv'))])
    runs.to_csv(args.out / 'recorded_runs.csv', index=False)
    err = runs.angle_error_deg
    good = share(err, 10)
    ok_b = abs(good - 86.0) <= 7.0
    print(f'[demo] B recorded runs: {len(runs)}, angle error <= 10 deg: {(err <= 10).sum()} = {good:.1f} % (Table I: 86 %): {"ok" if ok_b else "DIFFERS"}')
    print(f'[demo]   first 60: {share(err[:60], 10):.1f} % (83.3), rest: {share(err[60:], 10):.1f} % (90.0); <= 7 deg: {share(err, 7):.1f} % (76); <= 3 deg: {share(err, 3):.1f} % (31)')
    print(f'[demo]   error mean {err.mean():.2f}, median {err.median():.2f}, min {err.min():.2f}, max {err.max():.2f}, sd {err.std():.2f} deg (Table II sedan: 9.09, 5.35, 0.00, 179.98, 24.04)')
    print('[demo]   frames/s of the simulator, from the logs (information, no criterion):')
    for low, high in ((20, 1000), (10, 20), (8, 10), (0, 8)):
        part = runs[(runs.frames_per_s >= low) & (runs.frames_per_s < high)]
        name = f'{low} or more' if high == 1000 else f'{low} to {high}'
        print(f'[demo]     {name:>10}: {(part.angle_error_deg <= 10).sum():2d}/{len(part)} within 10 deg, longest simulated step {part.max_step_s.max():.3f} s')
    summary = {'A': ok_a, 'B': bool(ok_b), 'fig3': fig, 'share10': good, 'runs': len(runs)}
    (args.out / 'recount.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
