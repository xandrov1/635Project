"""
Trains PPO, SAC and CrossQ on the torque-limited pendulum.

Three commands:

  python train_rl.py time
      Trains each method briefly and estimates how long one full 200k-step run takes.
      Run this first to plan the rest.

  python train_rl.py tune
      Learning-rate search at 0.6x torque. For each method, tries 0.3x, 1x and 3x the
      RL Zoo default learning rate, with 2 tuning seeds (100, 101) each. Every model is
      scored on the same tuning set as the classical controller (13 angles x seeds 1000-1004),
      with the same rule: highest success rate, then lowest mean settling time.
      Saves results/rl_lr_tuning.csv and results/rl_lr_frozen.json.

  python train_rl.py train [--methods ...] [--torques ...] [--seeds ...]
      Final training with the frozen learning rates: one policy per method, torque limit
      and seed (default: all 3 methods x 9 torque limits x seeds 0-4 = 135 runs).
      Saves models/<method>/torque_<fraction>/seed_<seed>.zip.
      Runs that already have a saved model are skipped, so an interrupted run can be restarted.

Add --jobs N to tune or train to run N training runs at once (one CPU core each).

Hyperparameters are RL Zoo's Pendulum-v1 defaults (rl-zoo3 2.9.2, hyperparams/*.yml),
except the learning rate (tuned) and the training budget (the same --steps for every run;
default 200k). Use the same --steps for tune and train.
Every run trains on random starting angles over the full circle, with 20 s episodes.
"""

import argparse
import csv
import json
import multiprocessing
import os
import time

import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.env_util import make_vec_env
from sb3_contrib import CrossQ

from pendulum import TorqueLimitedPendulum
from evaluate import TORQUE_FRACTIONS, START_ANGLES_DEG, TUNING_SEEDS, run_episodes


DEFAULT_STEPS = 200_000   # training budget per run, the same for every method (--steps to change)
EPISODE_SECONDS = 20.0

TUNING_TORQUE = 0.6
LR_MULTIPLIERS = [0.3, 1.0, 3.0]
TUNING_TRAIN_SEEDS = [100, 101]
FINAL_SEEDS = [0, 1, 2, 3, 4]

ALGORITHMS = {"ppo": PPO, "sac": SAC, "crossq": CrossQ}

# RL Zoo defaults for Pendulum-v1 (n_timesteps and policy left out: the budget is set above,
# and every method uses MlpPolicy).
ZOO_DEFAULTS = {
    "ppo": dict(n_envs=4, n_steps=1024, gae_lambda=0.95, gamma=0.9, n_epochs=10,
                ent_coef=0.0, learning_rate=1e-3, clip_range=0.2,
                use_sde=True, sde_sample_freq=4),
    "sac": dict(learning_rate=1e-3),
    "crossq": dict(policy_delay=2, policy_kwargs=dict(net_arch=[256, 256]),
                   learning_rate=1e-3),   # CrossQ's library default learning rate
}


def build_model(method, torque_fraction, seed, lr_multiplier=1.0, log_dir=None):
    """Create a fresh model for one training run."""
    params = dict(ZOO_DEFAULTS[method])
    n_envs = params.pop("n_envs", 1)
    params["learning_rate"] = params["learning_rate"] * lr_multiplier

    env = make_vec_env(
        lambda: TorqueLimitedPendulum(torque_fraction=torque_fraction,
                                      episode_seconds=EPISODE_SECONDS),
        n_envs=n_envs, seed=seed,
    )
    return ALGORITHMS[method]("MlpPolicy", env, seed=seed, device="cpu",
                              tensorboard_log=log_dir, verbose=0, **params)


def model_path(models_dir, method, torque_fraction, seed):
    return os.path.join(models_dir, method, f"torque_{torque_fraction}", f"seed_{seed}.zip")


def batched_predict(model):
    """Turn a trained model into an act_batch function for evaluate.run_episodes."""
    def act_batch(obs, theta, theta_dot):
        actions, _ = model.predict(obs, deterministic=True)
        return actions
    return act_batch


def rl_policy(method, seed, models_dir="models"):
    """Factory for evaluate.evaluate: loads the policy trained for each torque limit."""
    def make_policy(env):
        path = model_path(models_dir, method, env.torque_fraction, seed)
        if not os.path.exists(path):
            raise FileNotFoundError(f"No trained model at {path}")
        return batched_predict(ALGORITHMS[method].load(path, device="cpu"))
    return make_policy


def score_on_tuning_set(model, torque_fraction):
    """Same tuning set and scores as tune_classical.py."""
    starts = [(angle, seed) for angle in START_ANGLES_DEG for seed in TUNING_SEEDS]
    results = run_episodes(torque_fraction, EPISODE_SECONDS, batched_predict(model), starts)
    successes = [r[0] for r in results]
    settle = [r[1] for r in results if r[0]]
    return {
        "success_rate": float(np.mean(successes)),
        "mean_settling_time": float(np.mean(settle)) if settle else float("inf"),
        "mean_effort": float(np.mean([r[2] for r in results])),
    }


def cmd_time(args):
    probe_steps = 5_000
    for method in args.methods:
        model = build_model(method, TUNING_TORQUE, seed=0)
        start = time.time()
        model.learn(total_timesteps=probe_steps)
        per_run = (time.time() - start) / probe_steps * args.steps
        print(f"{method:>6}: about {per_run / 60:.1f} min per {args.steps:,}-step run")


def _init_worker():
    """Each parallel worker uses one CPU thread, so N workers fill N cores without fighting."""
    import torch
    torch.set_num_threads(1)


def run_jobs(fn, jobs, n_jobs):
    """Run fn on every job, n_jobs at a time, and yield results as they finish."""
    if n_jobs == 1:
        for job in jobs:
            yield fn(job)
        return
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(n_jobs, initializer=_init_worker) as pool:
        yield from pool.imap_unordered(fn, jobs)


def _tune_job(job):
    """Train one learning-rate candidate at the tuning torque and score it."""
    method, mult, seed, steps, models_dir = job
    start = time.time()
    model = build_model(method, TUNING_TORQUE, seed, mult,
                        log_dir=os.path.join("logs", "tuning", method))
    model.learn(total_timesteps=steps, tb_log_name=f"lr_{mult}x_seed_{seed}")
    save_dir = os.path.join(models_dir, "tuning", method, f"lr_{mult}x")
    os.makedirs(save_dir, exist_ok=True)
    model.save(os.path.join(save_dir, f"seed_{seed}.zip"))
    scores = score_on_tuning_set(model, TUNING_TORQUE)
    return {"method": method, "lr_multiplier": mult, "seed": seed, "steps": steps,
            "learning_rate": ZOO_DEFAULTS[method]["learning_rate"] * mult,
            "minutes": round((time.time() - start) / 60, 1), **scores}


def _train_job(job):
    """Train one final policy, unless it already exists."""
    method, frac, seed, lr_mult, steps, models_dir = job
    path = model_path(models_dir, method, frac, seed)
    if os.path.exists(path):
        return f"{method} torque {frac}x seed {seed}: already trained, skipped"
    start = time.time()
    model = build_model(method, frac, seed, lr_mult, log_dir=os.path.join("logs", method))
    model.learn(total_timesteps=steps, tb_log_name=f"torque_{frac}_seed_{seed}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    model.save(path)
    return f"{method} torque {frac}x seed {seed}: done in {(time.time() - start) / 60:.1f} min"


def cmd_tune(args):
    os.makedirs("results", exist_ok=True)
    jobs = [(m, mult, s, args.steps, args.models_dir)
            for m in args.methods for mult in LR_MULTIPLIERS for s in TUNING_TRAIN_SEEDS]

    rows = []
    for i, row in enumerate(run_jobs(_tune_job, jobs, args.jobs), 1):
        rows.append(row)
        print(f"[{i}/{len(jobs)}] {row['method']:>6} lr x{row['lr_multiplier']:<3} "
              f"seed {row['seed']}: success {row['success_rate']:.2f}, "
              f"settling {row['mean_settling_time']:.2f}s ({row['minutes']} min)", flush=True)

    rows.sort(key=lambda r: (r["method"], r["lr_multiplier"], r["seed"]))
    with open("results/rl_lr_tuning.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Average the two tuning seeds, then apply the selection rule
    frozen = {}
    for method in args.methods:
        candidates = []
        for mult in LR_MULTIPLIERS:
            runs = [r for r in rows if r["method"] == method and r["lr_multiplier"] == mult]
            candidates.append({
                "lr_multiplier": mult,
                "learning_rate": runs[0]["learning_rate"],
                "success_rate": float(np.mean([r["success_rate"] for r in runs])),
                "mean_settling_time": float(np.mean([r["mean_settling_time"] for r in runs])),
            })
        best = min(candidates, key=lambda c: (-c["success_rate"], c["mean_settling_time"]))
        frozen[method] = best
        print(f"{method:>6}: frozen lr x{best['lr_multiplier']} = {best['learning_rate']:.0e}")

    with open("results/rl_lr_frozen.json", "w") as f:
        json.dump(frozen, f, indent=2)
    print("Saved results/rl_lr_tuning.csv and results/rl_lr_frozen.json")


def cmd_train(args):
    with open("results/rl_lr_frozen.json") as f:
        frozen = json.load(f)

    # Slowest method first, so the long runs start early and the short ones fill the gaps
    order = {"crossq": 0, "sac": 1, "ppo": 2}
    methods = sorted(args.methods, key=lambda m: order[m])
    jobs = [(m, t, s, frozen[m]["lr_multiplier"], args.steps, args.models_dir)
            for m in methods for t in args.torques for s in args.seeds]

    for i, message in enumerate(run_jobs(_train_job, jobs, args.jobs), 1):
        print(f"[{i}/{len(jobs)}] {message}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train RL agents on the torque-limited pendulum.")
    parser.add_argument("command", choices=["time", "tune", "train"])
    parser.add_argument("--methods", nargs="+", default=list(ALGORITHMS), choices=list(ALGORITHMS))
    parser.add_argument("--torques", nargs="+", type=float, default=TORQUE_FRACTIONS)
    parser.add_argument("--seeds", nargs="+", type=int, default=FINAL_SEEDS)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS,
                        help="training budget per run, in environment steps")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--jobs", type=int, default=1,
                        help="training runs at once (about one per CPU core)")
    args = parser.parse_args()

    {"time": cmd_time, "tune": cmd_tune, "train": cmd_train}[args.command](args)