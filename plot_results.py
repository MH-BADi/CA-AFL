"""Plot the saved runs (mean and standard deviation) and print a summary table."""
import argparse
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--results', default='results')
parser.add_argument('--out', default='figures')
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)

METHODS = [('fedavg', 'FedAvg', 'r'), ('afl', 'AFL', 'm'),
           ('ca_afl_C2', 'CA-AFL (C=2)', 'c'), ('ca_afl_C8', 'CA-AFL (C=8)', 'g')]
METRICS = [('avg_acc', 'Average accuracy'), ('worst_acc', 'Worst accuracy'),
           ('std_acc', 'STD of accuracy')]

data = {}
for folder, label, color in METHODS:
    files = sorted(glob.glob(os.path.join(args.results, folder, 'rep*.npz')))
    if files:
        runs = [np.load(f) for f in files]
        data[label] = color, len(runs), {k: np.array([run[k] for run in runs]) for k in runs[0].files}
if not data:
    raise SystemExit(f"No results found in '{args.results}'. Run train.py first.")

for xkey, xlabel, filename in [('rounds', 'Rounds', 'accuracy_vs_rounds.png'),
                               ('total_energy', 'Total energy (J)', 'accuracy_vs_energy.png')]:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (key, ylabel) in zip(axes, METRICS):
        for label, (color, n, d) in data.items():
            x, mean, std = d[xkey].mean(0), d[key].mean(0), d[key].std(0)
            ax.plot(x, mean, color, label=label, linewidth=1)
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.1)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.4)
    axes[0].legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, filename), dpi=200)

# Final accuracy is averaged over the last 50 rounds
print('| Method | Runs | Average accuracy | Worst client | STD | Total energy (J) |')
print('|---|---|---|---|---|---|')
for label, (color, n, d) in data.items():
    a, w, s = (d[key][:, -50:].mean() for key, _ in METRICS)
    print(f"| {label} | {n} | {a:.3f} | {w:.3f} | {s:.3f} | {d['total_energy'][:, -1].mean():.0f} |")
