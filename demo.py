"""
Live demo: classical controller vs. an RL policy on the same pendulum, side by side.

Both controllers are built for one motor strength (--design). The "Motor strength" slider
changes the motor they actually get, live.

Controls:
  Motor strength slider   the actual torque limit (x 5 N*m) for both pendulums
  Start angle slider      where Reset drops the pendulums from (0 = upright, 180 = hanging)
  Reset                   restart both pendulums from the start angle
  Push                    kick both pendulums (adds angular velocity)

Usage:
  python demo.py                              classical vs. SAC seed 0, designed for 2.0x
  python demo.py --design 0.4 --rl crossq     classical vs. CrossQ, designed for 0.4x
  python demo.py --rl none                    classical only
"""

import argparse
import json
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider

from pendulum import TorqueLimitedPendulum
from classical import HybridController, wrap_angle
from evaluate import in_band


HORIZONTAL_TORQUE = 5.0   # N*m, torque needed to hold the pendulum horizontal
PUSH_SPEED = 3.0          # rad/s added by the Push button


def load_classical(env, frozen_path):
    """Classical controller with the frozen settings for env's torque limit, or the defaults."""
    if os.path.exists(frozen_path):
        with open(frozen_path) as f:
            settings = json.load(f)["settings"].get(str(env.torque_fraction))
        if settings:
            return HybridController(env, pump_gain=settings["pump_gain"],
                                    switch_angle_deg=settings["switch_angle_deg"],
                                    q_scale=settings["q_scale"]), "tuned"
    return HybridController(env), "default settings"


def load_rl(method, design, seed, models_dir):
    """Trained RL policy for the design torque limit, or None if it hasn't been trained."""
    from train_rl import ALGORITHMS, model_path   # imported here so classical-only runs skip PyTorch
    path = model_path(models_dir, method, design, seed)
    if not os.path.exists(path):
        return None
    return ALGORITHMS[method].load(path, device="cpu")


class Panel:
    """One pendulum, its controller, and its drawing."""

    def __init__(self, ax_pend, ax_torque, name, design, act):
        self.name = name
        self.act = act   # act(obs, theta, theta_dot) -> torque array of shape (1,), or None
        self.env = TorqueLimitedPendulum(torque_fraction=design, episode_seconds=1e9)
        self.design_torque = design * HORIZONTAL_TORQUE
        self.time = 0.0
        self.balanced_since = None
        self.last_u = 0.0

        ax_pend.set_xlim(-1.3, 1.3)
        ax_pend.set_ylim(-1.3, 1.3)
        ax_pend.set_aspect("equal")
        ax_pend.axis("off")
        ax_pend.set_title(name, fontsize=13)
        ax_pend.plot([0], [0], "ko", markersize=6, zorder=3)
        self.rod, = ax_pend.plot([], [], lw=6, solid_capstyle="round", color="tab:blue")
        self.bob, = ax_pend.plot([], [], "o", markersize=14, color="tab:blue")
        self.status = ax_pend.text(0, -1.22, "", ha="center", fontsize=11)

        self.ax_torque = ax_torque
        ax_torque.set_xlim(-self.design_torque * 1.1, self.design_torque * 1.1)
        ax_torque.set_yticks([])
        ax_torque.set_xlabel("Torque applied (N·m)  ·  dashed = motor limit", fontsize=9)
        self.bar = ax_torque.barh([0], [0], height=0.6, color="tab:orange")[0]
        self.limit_lines = [ax_torque.axvline(0, ls="--", color="tab:red"),
                            ax_torque.axvline(0, ls="--", color="tab:red")]

        if act is None:
            ax_pend.text(0, 0.3, "No trained model yet", ha="center", fontsize=12, color="gray")

    def reset(self, theta, theta_dot):
        self.env.reset(seed=0)
        self.env.state = np.array([theta, theta_dot])
        self.time = 0.0
        self.balanced_since = None

    def set_motor(self, fraction):
        # The controller keeps its design; only the physical motor changes
        self.env.max_torque = fraction * HORIZONTAL_TORQUE

    def step(self):
        if self.act is None:
            return
        theta, theta_dot = self.env.state
        obs = self.env._get_obs()
        action = np.asarray(self.act(obs, theta, theta_dot), dtype=np.float32).reshape(1)
        self.last_u = float(np.clip(action[0], -self.env.max_torque, self.env.max_torque))
        self.env.step(action)
        self.time += self.env.dt

        theta, theta_dot = self.env.state
        if in_band(theta, theta_dot):
            if self.balanced_since is None:
                self.balanced_since = self.time
        else:
            self.balanced_since = None

    def draw(self):
        theta = self.env.state[0]
        x, y = np.sin(theta), np.cos(theta)   # theta = 0 points straight up
        self.rod.set_data([0, x], [0, y])
        self.bob.set_data([x], [y])

        if self.act is None:
            self.status.set_text("")
        elif self.balanced_since is not None:
            self.status.set_text(f"Balanced since {self.balanced_since:.1f} s")
            self.status.set_color("tab:green")
        else:
            angle = abs(np.rad2deg(wrap_angle(theta)))
            self.status.set_text(f"Swinging up  ·  {angle:.0f}° from upright  ·  {self.time:.1f} s")
            self.status.set_color("black")

        self.bar.set_width(self.last_u)
        limit = self.env.max_torque
        self.limit_lines[0].set_xdata([-limit, -limit])
        self.limit_lines[1].set_xdata([limit, limit])
        return [self.rod, self.bob, self.status, self.bar, *self.limit_lines]


def main():
    parser = argparse.ArgumentParser(description="Live demo: classical vs. RL pendulum control.")
    parser.add_argument("--design", type=float, default=2.0,
                        help="motor strength the controllers were built for (a grid value)")
    parser.add_argument("--rl", default="sac", choices=["ppo", "sac", "crossq", "none"])
    parser.add_argument("--seed", type=int, default=0, help="which trained RL seed to load")
    parser.add_argument("--start", type=float, default=180.0, help="starting angle in degrees")
    parser.add_argument("--frozen", default="results/classical_frozen.json")
    parser.add_argument("--models-dir", default="models")
    args = parser.parse_args()

    panels_wanted = 1 if args.rl == "none" else 2
    fig = plt.figure(figsize=(6 * panels_wanted, 7.5))
    fig.suptitle(f"Controllers designed for a {args.design}× motor", fontsize=14)

    # Layout: pendulums on top, torque bars below them, controls at the bottom
    panels = []
    width = 0.8 / panels_wanted
    specs = [("classical", None)] + ([("rl", args.rl)] if args.rl != "none" else [])
    for i, (kind, method) in enumerate(specs):
        left = 0.1 + i * width
        ax_pend = fig.add_axes([left + 0.02, 0.38, width - 0.04, 0.52])
        ax_torque = fig.add_axes([left + 0.04, 0.27, width - 0.08, 0.05])

        if kind == "classical":
            env = TorqueLimitedPendulum(torque_fraction=args.design)
            controller, note = load_classical(env, args.frozen)
            act = lambda obs, th, w, c=controller: c.act(th, w)
            name = f"Classical: energy swing-up + LQR ({note})"
        else:
            model = load_rl(method, args.design, args.seed, args.models_dir)
            act = None if model is None else (
                lambda obs, th, w, m=model: m.predict(obs, deterministic=True)[0])
            name = f"RL: {method.upper()} (seed {args.seed})"
        panels.append(Panel(ax_pend, ax_torque, name, args.design, act))

    ax_motor = fig.add_axes([0.25, 0.15, 0.55, 0.03])
    ax_angle = fig.add_axes([0.25, 0.10, 0.55, 0.03])
    ax_reset = fig.add_axes([0.30, 0.025, 0.15, 0.05])
    ax_push = fig.add_axes([0.55, 0.025, 0.15, 0.05])
    motor = Slider(ax_motor, "Motor strength (× 5 N·m)", 0.05, 2.0,
                   valinit=args.design, valstep=0.05)
    start = Slider(ax_angle, "Start angle (°)", 0, 180, valinit=args.start, valstep=5)
    reset_btn = Button(ax_reset, "Reset")
    push_btn = Button(ax_push, "Push")

    def reset(_=None):
        theta = np.deg2rad(start.val)
        for p in panels:
            p.reset(theta, 0.0)
            p.set_motor(motor.val)

    def push(_=None):
        for p in panels:
            p.env.state[1] += PUSH_SPEED

    def on_motor(val):
        for p in panels:
            p.set_motor(val)

    motor.on_changed(on_motor)
    reset_btn.on_clicked(reset)
    push_btn.on_clicked(push)
    reset()

    def update(_frame):
        artists = []
        for p in panels:
            p.step()
            artists += p.draw()
        return artists

    # One simulation step (0.05 s) per frame; the demo runs in real time
    anim = FuncAnimation(fig, update, interval=50, blit=False, cache_frame_data=False)
    fig._demo_widgets = (motor, start, reset_btn, push_btn, anim)   # keep references alive
    plt.show()


if __name__ == "__main__":
    main()