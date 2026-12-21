"""Write random smooth drone paths (t, x, y, z, yaw) in the same ranges as trajectory.csv."""
import argparse
import os

import numpy as np

# Range of each column, as in trajectory.csv
RANGES = {"x": (-0.4, 0.4), "y": (-0.2, 0.2), "z": (3.0, 9.0), "yaw": (-35.0, 35.0)}
WAVES = 4          # sine waves added up for each column
SLOWEST = 0.03     # lowest wave frequency [Hz]
FASTEST = 0.3      # highest wave frequency [Hz]


def random_path(duration, dt, rng):
    """One path: each column is a sum of slow sines, scaled to fill its range."""
    t = np.arange(0, duration + dt / 2, dt)
    columns = [t]
    for low, high in RANGES.values():
        freqs = rng.uniform(SLOWEST, FASTEST, WAVES)
        phases = rng.uniform(0, 2 * np.pi, WAVES)
        wave = np.sin(2 * np.pi * freqs[:, None] * t + phases[:, None]).sum(0)
        wave = (wave - wave.min()) / (wave.max() - wave.min())  # 0 to 1
        columns.append(low + (high - low) * wave)
    return np.column_stack(columns)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--paths", type=int, default=10, help="number of paths")
    parser.add_argument("--duration", type=float, default=60.0, help="length of each path [s]")
    parser.add_argument("--dt", type=float, default=0.01, help="time between rows [s]")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="paths", help="output folder")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    for i in range(args.paths):
        name = os.path.join(args.out, f"path_{i:03d}.csv")
        np.savetxt(name, random_path(args.duration, args.dt, rng), fmt="%.4f",
                   delimiter=",", header="t,x,y,z,yaw", comments="")
    print(f"{args.paths} paths of {args.duration:g} s saved in {args.out}/")


if __name__ == "__main__":
    main()
