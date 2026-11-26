"""
Tunes the classical hybrid controller separately for each torque limit.

For every torque limit, every combination of
    pump_gain        in {1, 2, 5, 10, 20}
    switch_angle_deg in {15, 20, 30}
    q_scale          in {0.3, 1, 3}
(45 combinations) is run on the TUNING set: all 13 starting angles x 5 tuning
seeds (1000-1004). These seeds never overlap the evaluation seeds (0-19).

Selection rule (same as the RL learning-rate search):
    1. highest success rate
    2. tie-break: lowest mean settling time (over successful episodes)

Outputs:
    results/classical_tuning_all.csv  every combination's scores (for the sensitivity check)
    results/classical_frozen.json     the chosen settings per torque limit, frozen for the sweep

"""

import argparse
import csv
import itertools
import json
import os

import numpy as np

from pendulum import TorqueLimitedPendulum
from classical import HybridController
from evaluate import TORQUE_FRACTIONS, START_ANGLES_DEG, TUNING_SEEDS, run_episode


PUMP_GAINS = [1.0, 2.0, 5.0, 10.0, 20.0]
SWITCH_ANGLES_DEG = [15.0, 20.0, 30.0]
Q_SCALES = [0.3, 1.0, 3.0]


def score_settings(frac, pump_gain, switch_angle_deg, q_scale, episode_seconds):
    """Run one setting on the tuning set and return its summary scores."""
    env = TorqueLimitedPendulum(torque_fraction=frac, episode_seconds=episode_seconds)
    controller = HybridController(env, pump_gain=pump_gain,
                                  switch_angle_deg=switch_angle_deg, q_scale=q_scale)
    act = lambda obs, theta, theta_dot: controller.act(theta, theta_dot)

    successes, settle_times, efforts = [], [], []
    for angle in START_ANGLES_DEG:
        for seed in TUNING_SEEDS:
            success, t_settle, effort = run_episode(env, act, angle, seed)
            successes.append(success)
            efforts.append(effort)
            if success:
                settle_times.append(t_settle)

    return {
        "success_rate": float(np.mean(successes)),
        # No successes -> infinite settling time, so it always loses a tie-break
        "mean_settling_time": float(np.mean(settle_times)) if settle_times else float("inf"),
        "mean_effort": float(np.mean(efforts)),
    }


def main(episode_seconds, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    all_path = os.path.join(out_dir, "classical_tuning_all.csv")
    frozen_path = os.path.join(out_dir, "classical_frozen.json")

    grid = list(itertools.product(PUMP_GAINS, SWITCH_ANGLES_DEG, Q_SCALES))
    fields = ["torque_fraction", "pump_gain", "switch_angle_deg", "q_scale",
              "success_rate", "mean_settling_time", "mean_effort"]
    frozen = {}

    with open(all_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for frac in TORQUE_FRACTIONS:
            rows = []
            for pump_gain, switch_angle, q_scale in grid:
                scores = score_settings(frac, pump_gain, switch_angle, q_scale, episode_seconds)
                row = {"torque_fraction": frac, "pump_gain": pump_gain,
                       "switch_angle_deg": switch_angle, "q_scale": q_scale, **scores}
                rows.append(row)
                writer.writerow(row)

            # Highest success rate first, then lowest settling time
            best = min(rows, key=lambda r: (-r["success_rate"], r["mean_settling_time"]))
            frozen[str(frac)] = {
                "pump_gain": best["pump_gain"],
                "switch_angle_deg": best["switch_angle_deg"],
                "q_scale": best["q_scale"],
                "tuning_success_rate": best["success_rate"],
                "tuning_mean_settling_time": best["mean_settling_time"],
            }
            print(f"torque {frac:>4}x: pump_gain={best['pump_gain']:<4} "
                  f"switch={best['switch_angle_deg']:<4} q_scale={best['q_scale']:<4} "
                  f"success={best['success_rate']:.2f} "
                  f"settling={best['mean_settling_time']:.2f}s")

    with open(frozen_path, "w") as f:
        json.dump({"episode_seconds": episode_seconds, "settings": frozen}, f, indent=2)

    print(f"Saved {all_path}")
    print(f"Saved {frozen_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tune the classical controller per torque limit.")
    parser.add_argument("--episode-seconds", type=float, default=20.0)
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    main(args.episode_seconds, args.out_dir)