"""
Runs a controller over the evaluation grid and records per-episode metrics.

Grid:   torque limit x starting angle x episodes (one seed per episode)
Output: a CSV with one row per episode:
        label, torque_fraction, start_angle_deg, seed, success, settling_time, effort

Metrics:
  success        |theta| < 10 deg and |theta_dot| < 0.5 rad/s at every step of the final 2 s
  settling_time  first time after which the pendulum stays in that band until the end
                 (only meaningful for successful episodes; NaN otherwise)
  effort         sum of u^2 * dt over the episode

A controller is passed in as a factory: make_policy(env) -> act_batch.
act_batch(obs, theta, theta_dot) receives arrays for many episodes at once
(shapes (N, 3), (N,), (N,)) and returns torques of shape (N, 1).
All episodes of one torque limit run side by side, so an RL policy is asked
for every action in a single batch, which keeps evaluation fast.

Usage:
    python evaluate.py --out results/classical_default.csv                       (untuned defaults)
    python evaluate.py --frozen results/classical_frozen.json --out results/classical_tuned.csv
    python evaluate.py --rl sac                                                  (all 5 trained seeds)

Motor degradation (controller designed for one torque limit, run on every weaker one):
    python evaluate.py --degradation --frozen results/classical_frozen.json
    python evaluate.py --degradation --rl sac
Output goes to results/degradation/. The column design_torque_fraction is the limit the
controller was built for; torque_fraction is the motor it actually ran on.
"""

import argparse
import csv
import json
import os

import numpy as np

from pendulum import TorqueLimitedPendulum
from classical import HybridController, wrap_angle


TORQUE_FRACTIONS = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0]
START_ANGLES_DEG = list(range(0, 181, 15))
EVAL_SEEDS = list(range(0, 20))          # evaluation episodes
TUNING_SEEDS = list(range(1000, 1005))   # tuning episodes, never used for evaluation

SUCCESS_ANGLE_DEG = 10.0
SUCCESS_SPEED = 0.5      # rad/s
SUCCESS_WINDOW_S = 2.0


def in_band(theta, theta_dot):
    return (abs(np.rad2deg(wrap_angle(theta))) < SUCCESS_ANGLE_DEG
            and abs(theta_dot) < SUCCESS_SPEED)


def summarize(band, effort, dt):
    """
    Turn one episode's in-band record into (success, settling_time, effort).
    band[j] says whether the pendulum was in the success band at time j * dt
    (band[0] is the starting state), so settling time is exact.
    """
    window = int(round(SUCCESS_WINDOW_S / dt))
    success = bool(all(band[-window:]))

    settling_time = float("nan")
    if success:
        # Walk back from the end to find where the final in-band stretch began
        k = len(band)
        while k > 0 and band[k - 1]:
            k -= 1
        settling_time = k * dt

    return success, settling_time, effort


def run_episode(env, act, start_angle_deg, seed):
    """Run one episode with a single-episode controller act(obs, theta, theta_dot)."""
    obs, _ = env.reset(seed=seed, options={"start_angle_deg": start_angle_deg})
    theta, theta_dot = env.state

    band = [in_band(theta, theta_dot)]   # starting state, time 0
    effort = 0.0
    done = False
    while not done:
        action = act(obs, theta, theta_dot)
        u = float(np.clip(action[0], -env.max_torque, env.max_torque))
        effort += u**2 * env.dt

        obs, _, terminated, truncated, info = env.step(action)
        theta, theta_dot = info["theta"], info["theta_dot"]
        band.append(in_band(theta, theta_dot))
        done = terminated or truncated

    return summarize(band, effort, env.dt)


def run_episodes(torque_fraction, episode_seconds, act_batch, starts):
    """
    Run many episodes side by side, one environment per episode.
    starts: list of (start_angle_deg, seed). Returns a list of (success, settling_time, effort).
    """
    envs = [TorqueLimitedPendulum(torque_fraction=torque_fraction,
                                  episode_seconds=episode_seconds) for _ in starts]
    n = len(envs)
    obs = np.zeros((n, 3), dtype=np.float32)
    theta = np.zeros(n)
    theta_dot = np.zeros(n)
    for i, (env, (angle, seed)) in enumerate(zip(envs, starts)):
        obs[i], _ = env.reset(seed=seed, options={"start_angle_deg": angle})
        theta[i], theta_dot[i] = env.state

    n_steps = envs[0].max_steps
    dt = envs[0].dt
    max_torque = envs[0].max_torque
    band = np.zeros((n, n_steps + 1), dtype=bool)   # column 0 is the starting state
    effort = np.zeros(n)
    for i in range(n):
        band[i, 0] = in_band(theta[i], theta_dot[i])

    for t in range(n_steps):
        actions = np.asarray(act_batch(obs, theta, theta_dot), dtype=np.float32).reshape(n, 1)
        effort += np.clip(actions[:, 0], -max_torque, max_torque) ** 2 * dt
        for i, env in enumerate(envs):
            obs[i], _, _, _, info = env.step(actions[i])
            theta[i], theta_dot[i] = info["theta"], info["theta_dot"]
            band[i, t + 1] = in_band(theta[i], theta_dot[i])

    return [summarize(band[i], float(effort[i]), dt) for i in range(n)]


def evaluate(make_policy, out_path, torque_fractions=TORQUE_FRACTIONS,
             start_angles=START_ANGLES_DEG, seeds=EVAL_SEEDS,
             episode_seconds=20.0, label="", torque_pairs=None):
    """
    Evaluate a controller over the grid and write one CSV row per episode.

    torque_pairs: list of (design_fraction, actual_fraction). The controller is built for the
    design torque limit (classical settings and LQR gains, or the RL policy trained at that limit)
    and the episodes run on a motor with the actual torque limit. Default: design == actual for
    every value in torque_fractions, i.e. the normal evaluation.
    """
    if torque_pairs is None:
        torque_pairs = [(frac, frac) for frac in torque_fractions]

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fields = ["label", "design_torque_fraction", "torque_fraction", "start_angle_deg", "seed",
              "success", "settling_time", "effort"]

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for design, actual in torque_pairs:
            design_env = TorqueLimitedPendulum(torque_fraction=design,
                                               episode_seconds=episode_seconds)
            act_batch = make_policy(design_env)
            starts = [(angle, seed) for angle in start_angles for seed in seeds]
            results = run_episodes(actual, episode_seconds, act_batch, starts)

            for (angle, seed), (success, t_settle, effort) in zip(starts, results):
                writer.writerow({
                    "label": label,
                    "design_torque_fraction": design,
                    "torque_fraction": actual,
                    "start_angle_deg": angle,
                    "seed": seed,
                    "success": int(success),
                    "settling_time": t_settle,
                    "effort": effort,
                })

            rate = np.mean([r[0] for r in results])
            if design == actual:
                print(f"torque {actual:>4}x: success rate {rate:.2f}")
            else:
                print(f"designed for {design:>4}x, motor {actual:>4}x: success rate {rate:.2f}")

    print(f"Saved {out_path}")


def degradation_pairs(torque_fractions=TORQUE_FRACTIONS):
    """Every (design, actual) pair where the motor is as strong as designed or weaker."""
    return [(d, a) for d in torque_fractions for a in torque_fractions if a <= d]


def _batched(controller):
    """Wrap a single-episode controller so it acts on a batch of episodes."""
    def act_batch(obs, theta, theta_dot):
        return np.array([controller.act(th, w) for th, w in zip(theta, theta_dot)])
    return act_batch


def classical_policy(pump_gain=5.0, switch_angle_deg=20.0, q_scale=1.0):
    """Factory for the hybrid controller with one setting for every torque limit."""
    def make_policy(env):
        return _batched(HybridController(env, pump_gain=pump_gain,
                                         switch_angle_deg=switch_angle_deg, q_scale=q_scale))
    return make_policy


def frozen_classical_policy(frozen_path):
    """Factory that builds the hybrid controller with the frozen settings for each torque limit."""
    with open(frozen_path) as f:
        settings = json.load(f)["settings"]

    def make_policy(env):
        s = settings[str(env.torque_fraction)]
        return _batched(HybridController(env, pump_gain=s["pump_gain"],
                                         switch_angle_deg=s["switch_angle_deg"],
                                         q_scale=s["q_scale"]))
    return make_policy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a controller over the grid.")
    parser.add_argument("--out", default="results/classical_default.csv")
    parser.add_argument("--episode-seconds", type=float, default=20.0)
    parser.add_argument("--frozen", default=None,
                        help="JSON from tune_classical.py; overrides the three settings below")
    parser.add_argument("--pump-gain", type=float, default=5.0)
    parser.add_argument("--switch-angle", type=float, default=20.0)
    parser.add_argument("--q-scale", type=float, default=1.0)
    parser.add_argument("--rl", default=None, choices=["ppo", "sac", "crossq"],
                        help="evaluate trained RL policies instead of the classical controller")
    parser.add_argument("--rl-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--torques", nargs="+", type=float, default=TORQUE_FRACTIONS)
    parser.add_argument("--degradation", action="store_true",
                        help="test each controller on every weaker motor than it was designed for")
    args = parser.parse_args()
    pairs = degradation_pairs(args.torques) if args.degradation else None

    if args.rl:
        from train_rl import rl_policy   # imported here so classical runs don't load PyTorch
        for seed in args.rl_seeds:
            folder = "results/degradation" if args.degradation else "results/rl"
            evaluate(rl_policy(args.rl, seed, args.models_dir),
                     out_path=f"{folder}/{args.rl}_seed{seed}.csv",
                     torque_fractions=args.torques, torque_pairs=pairs,
                     episode_seconds=args.episode_seconds,
                     label=f"{args.rl}_seed{seed}")
    else:
        if args.frozen:
            policy = frozen_classical_policy(args.frozen)
        else:
            policy = classical_policy(args.pump_gain, args.switch_angle, args.q_scale)
        out = "results/degradation/classical.csv" if args.degradation else args.out
        evaluate(policy, out_path=out, torque_fractions=args.torques, torque_pairs=pairs,
                 episode_seconds=args.episode_seconds, label="classical")