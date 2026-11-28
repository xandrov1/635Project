"""
Builds every figure for the report from the CSVs in results/.

Figures (saved to figures/):
  1_success_heatmaps.png       success rate over motor strength x starting angle, per method
  2_settling_heatmaps.png      mean settling time (successful episodes), per method
  3_effort_heatmaps.png        mean control effort, per method
  4_rl_minus_classical.png     where each RL method beats or loses to classical, per metric
  5_degradation_matrices.png   success when the motor is weaker than designed/trained for
  6_degradation_summary.png    average success vs. how much weaker the motor is
  7_seed_spread.png            success of each RL training seed vs. classical

It also writes figures/summary_by_torque.csv (success, settling time and effort per method
and torque limit) for tables in the report.

RL numbers are averaged over the 5 training seeds unless a figure says otherwise.

Usage:
  python plots.py
"""

import csv
import glob
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm


RESULTS = "results"
OUT = "figures"
TORQUES = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0]
ANGLES = list(range(0, 181, 15))
METHODS = ["classical", "sac", "ppo", "crossq"]
RL_METHODS = ["sac", "ppo", "crossq"]
NAMES = {"classical": "Classical (swing-up + LQR)", "sac": "SAC", "ppo": "PPO", "crossq": "CrossQ"}

# Colors: one fixed color per method, a one-hue ramp for magnitudes, blue/red for "who wins"
COLORS = {"classical": "#191919", "sac": "#257de0", "ppo": "#f47230", "crossq": "#00b894"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue", ["#f4f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list(
    "red_gray_blue", ["#b3261e", "#ec4647", "#f5a3a3", "#efefef", "#9dc8f7", "#338ced", "#1757ac"])
NO_DATA = "#d9d9d9"

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": TEXT, "figure.dpi": 150, "savefig.bbox": "tight",
})


# loading

def read_rows(path, **extra):
    """Read a results CSV into a list of dicts with numeric fields converted."""
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "design": float(r.get("design_torque_fraction") or r["torque_fraction"]),
                "torque": float(r["torque_fraction"]),
                "angle": int(float(r["start_angle_deg"])),
                "success": int(r["success"]),
                "settling": float(r["settling_time"]),
                "effort": float(r["effort"]),
                **extra,
            })
    return rows


def load_normal():
    rows = read_rows(os.path.join(RESULTS, "classical_tuned.csv"), method="classical", tseed=0)
    for path in sorted(glob.glob(os.path.join(RESULTS, "rl", "*_seed*.csv"))):
        name = os.path.basename(path)[:-4]
        method, seed = name.split("_seed")
        rows += read_rows(path, method=method, tseed=int(seed))
    return rows


def load_degradation():
    rows = read_rows(os.path.join(RESULTS, "degradation", "classical.csv"), method="classical", tseed=0)
    for path in sorted(glob.glob(os.path.join(RESULTS, "degradation", "*_seed*.csv"))):
        name = os.path.basename(path)[:-4]
        method, seed = name.split("_seed")
        rows += read_rows(path, method=method, tseed=int(seed))
    return rows


def grid(rows, method, value, row_key="torque", row_vals=TORQUES, col_key="angle",
         col_vals=ANGLES, only_success=False):
    """Average `value` into a rows x cols array; NaN where there is no data."""
    sums = np.zeros((len(row_vals), len(col_vals)))
    counts = np.zeros_like(sums)
    r_index = {v: i for i, v in enumerate(row_vals)}
    c_index = {v: j for j, v in enumerate(col_vals)}
    for r in rows:
        if r["method"] != method or (only_success and not r["success"]):
            continue
        i, j = r_index.get(r[row_key]), c_index.get(r[col_key])
        if i is None or j is None:
            continue
        sums[i, j] += r[value]
        counts[i, j] += 1
    with np.errstate(invalid="ignore"):
        return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


# drawing helpers 

def style_heatmap_axes(ax, title, xlabels, ylabels, xlabel, ylabel):
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xticks(range(len(xlabels)))
    ax.set_xticklabels(xlabels, fontsize=8)
    ax.set_yticks(range(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_heatmap(ax, data, cmap, norm, title, annotate=None, xlabels=ANGLES,
                 ylabels=TORQUES, xlabel="Starting angle (° from upright)",
                 ylabel="Motor strength (× 5 N·m)"):
    """One heatmap; NaN cells are drawn gray and hatched (no data)."""
    masked = np.ma.masked_invalid(data)
    cmap = cmap.copy()
    cmap.set_bad(NO_DATA)
    im = ax.imshow(masked, cmap=cmap, norm=norm, origin="lower", aspect="auto")
    for i, j in zip(*np.where(np.isnan(data))):
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="///",
                                   edgecolor="#bdbdbd", linewidth=0))
    if annotate:
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                if not np.isnan(data[i, j]):
                    value = data[i, j]
                    shade = norm(value) if norm is not None else value
                    color = "white" if shade > 0.6 else TEXT
                    ax.text(j, i, annotate(value), ha="center", va="center", fontsize=7, color=color)
    style_heatmap_axes(ax, title, xlabels, ylabels, xlabel, ylabel)
    return im


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")


# figures 

def fig_metric_heatmaps(rows, value, name, title, cbar_label, norm, annotate=None, only_success=False):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for ax, method in zip(axes.flat, METHODS):
        data = grid(rows, method, value, only_success=only_success)
        if value == "success":
            data = data * 100
        im = draw_heatmap(ax, data, SEQUENTIAL, norm, NAMES[method], annotate=annotate)
    fig.colorbar(im, ax=axes, shrink=0.6, label=cbar_label)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    save(fig, name)


def fig_rl_minus_classical(rows):
    """Rows = RL method, columns = metric. Blue = RL better, red = classical better."""
    metrics = [
        ("success", "Success rate (RL − classical, points)", 1, False, 100),
        ("settling", "Settling time (classical − RL, s)", -1, True, 5),
        ("effort", "Control effort (classical − RL, Σ u²·dt)", -1, False, 30),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(17, 12), constrained_layout=True)
    classical = {m[0]: grid(rows, "classical", m[0], only_success=m[3]) for m in metrics}
    for r, method in enumerate(RL_METHODS):
        for c, (value, label, sign, only_success, limit) in enumerate(metrics):
            rl = grid(rows, method, value, only_success=only_success)
            if value == "success":
                diff = (rl - classical[value]) * 100
            else:
                diff = sign * (rl - classical[value])
            diff = np.clip(diff, -limit, limit)
            norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
            im = draw_heatmap(axes[r, c], diff, DIVERGING, norm,
                              f"{NAMES[method]}: {label.split(' (')[0].lower()}")
            if r == len(RL_METHODS) - 1:
                fig.colorbar(im, ax=axes[:, c], location="bottom", shrink=0.8, label=label)
    fig.suptitle("Where RL beats classical (blue) and where classical wins (red)\n"
                 "Gray hatched: no data (settling time needs a successful episode on both sides). "
                 "Effort differences beyond ±30 are shown at full color",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    save(fig, "4_rl_minus_classical.png")


def fig_degradation_matrices(rows):
    fig, axes = plt.subplots(2, 2, figsize=(13, 11), constrained_layout=True)
    norm = plt.Normalize(0, 100)
    for ax, method in zip(axes.flat, METHODS):
        data = grid(rows, method, "success", row_key="design", row_vals=TORQUES,
                    col_key="torque", col_vals=TORQUES) * 100
        im = draw_heatmap(ax, data, SEQUENTIAL, norm, NAMES[method],
                          annotate=lambda v: f"{v:.0f}",
                          xlabels=TORQUES, ylabels=TORQUES,
                          xlabel="Actual motor strength (× 5 N·m)",
                          ylabel="Designed / trained for (× 5 N·m)")
        ax.plot([-0.5, 8.5], [-0.5, 8.5], color=MUTED, linewidth=0.8, linestyle=":")
    fig.colorbar(im, ax=axes, shrink=0.6, label="Success rate (%)")
    fig.suptitle("Motor degradation: success when the motor is weaker than the controller expects\n"
                 "Diagonal = the motor it was built for. Cells left of the diagonal = weaker motor. "
                 "Gray hatched = not tested.",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    save(fig, "5_degradation_matrices.png")


def fig_degradation_summary(rows):
    """Average success, grouped by actual motor strength as a share of the design strength."""
    bins = [(1.0, 1.01, "100%\n(as designed)"), (0.66, 1.0, "67–99%"), (0.4, 0.66, "40–66%"),
            (0.2, 0.4, "20–39%"), (0.0, 0.2, "under 20%")]
    fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    for method in METHODS:
        means = []
        for lo, hi, _ in bins:
            vals = [r["success"] for r in rows if r["method"] == method
                    and lo <= r["torque"] / r["design"] < hi]
            means.append(100 * np.mean(vals) if vals else np.nan)
        ax.plot(range(len(bins)), means, marker="o", markersize=8, linewidth=2,
                color=COLORS[method], label=NAMES[method])
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels([b[2] for b in bins])
    ax.set_xlabel("Actual motor strength, as a share of what the controller was built for")
    ax.set_ylabel("Average success rate (%)")
    ax.set_ylim(0, 105)
    ax.set_xlim(-0.2, len(bins) - 0.8)
    ax.grid(axis="y", color=GRID)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left")
    ax.set_title("As the motor weakens, classical holds up and RL falls off",
                 loc="left", fontweight="bold", fontsize=13)
    save(fig, "6_degradation_summary.png")


def fig_seed_spread(rows):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True, constrained_layout=True)
    classical = [100 * np.mean([r["success"] for r in rows
                                if r["method"] == "classical" and r["torque"] == t]) for t in TORQUES]
    for ax, method in zip(axes, RL_METHODS):
        for k, value in enumerate(classical):
            ax.plot([k - 0.32, k + 0.32], [value, value], color=COLORS["classical"],
                    linewidth=2, label="Classical" if k == 0 else None, zorder=2)
        for k, t in enumerate(TORQUES):
            seeds = sorted({r["tseed"] for r in rows if r["method"] == method})
            vals = [100 * np.mean([r["success"] for r in rows if r["method"] == method
                                   and r["torque"] == t and r["tseed"] == s]) for s in seeds]
            jitter = np.linspace(-0.18, 0.18, len(vals))
            ax.scatter(k + jitter, vals, s=40, color=COLORS[method], edgecolor="white",
                       linewidth=1, zorder=3, label="One training seed" if k == 0 else None)
        ax.set_xticks(range(len(TORQUES)))
        ax.set_xticklabels(TORQUES)
        ax.set_xlabel("Motor strength (× 5 N·m)")
        ax.set_title(NAMES[method], loc="left", fontweight="bold")
        ax.set_ylim(-5, 105)
        ax.grid(axis="y", color=GRID)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Success rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False,
               bbox_to_anchor=(1.0, 1.06))
    fig.suptitle("How much RL depends on the training seed: each dot is one of 5 training runs",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    save(fig, "7_seed_spread.png")


def write_summary(rows):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "summary_by_torque.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "torque_fraction", "success_rate_pct", "mean_settling_time_s",
                    "mean_effort", "episodes"])
        for method in METHODS:
            for t in TORQUES:
                sel = [r for r in rows if r["method"] == method and r["torque"] == t]
                ok = [r["settling"] for r in sel if r["success"]]
                w.writerow([method, t, round(100 * np.mean([r["success"] for r in sel]), 1),
                            round(float(np.mean(ok)), 2) if ok else "",
                            round(float(np.mean([r["effort"] for r in sel])), 2), len(sel)])
    print(f"Saved {path}")


def main():
    normal = load_normal()
    degradation = load_degradation()

    fig_metric_heatmaps(normal, "success", "1_success_heatmaps.png",
                        "Success rate on the motor each controller was built for",
                        "Success rate (%)", plt.Normalize(0, 100),
                        annotate=lambda v: f"{v:.0f}")
    fig_metric_heatmaps(normal, "settling", "2_settling_heatmaps.png",
                        "Settling time (successful episodes only). Lower is faster. "
                        "Gray hatched: no successful episodes",
                        "Mean settling time (s)", plt.Normalize(0, 20), only_success=True)
    fig_metric_heatmaps(normal, "effort", "3_effort_heatmaps.png",
                        "Control effort (how hard the motor works). Lower is more efficient",
                        "Mean effort, Σ u²·dt (log scale)", LogNorm(0.1, 300))
    fig_rl_minus_classical(normal)
    fig_degradation_matrices(degradation)
    fig_degradation_summary(degradation)
    fig_seed_spread(normal)
    write_summary(normal)


if __name__ == "__main__":
    main()
