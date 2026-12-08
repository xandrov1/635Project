# Reinforcement Learning and Classical Control?

Classical control (energy swing-up + LQR) vs. RL (PPO, SAC, CrossQ) on a torque-limited pendulum, including a test on weaker motors than each controller was built for.

## Install

Python 3.10+:

```bash
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

## Rebuild the figures

The results are already in `results/`:

```bash
python plots.py
```

Figures are saved to `figures/`.

## Run the full experiment

**Classical controller** (about 10 minutes):

```bash
python tune_classical.py
python evaluate.py --frozen results/classical_frozen.json --out results/classical_tuned.csv
python evaluate.py --degradation --frozen results/classical_frozen.json
```

**RL** (many hours; we used a 32-core AWS EC2 instance):

```bash
python train_rl.py tune --jobs 18
python train_rl.py train --jobs 30
python evaluate.py --rl sac
python evaluate.py --degradation --rl sac
```

Repeat the two `evaluate.py` lines with `ppo` and `crossq`. Set `--jobs` to about your number of CPU cores. If training stops, rerun the same command; finished runs are skipped.

Then rebuild the figures with `python plots.py`.

## Live demo

The two SAC models the demo uses are included in `models/`, so the demo runs right after installing. No training needed.

```bash
python demo.py --design 0.05 --start 90
python demo.py --design 1.0 --start 135
```

In the second one, slide the motor strength down to 0.6 and press **Reset**.

To run the demo with other motor strengths or RL methods, train those models first (see above).