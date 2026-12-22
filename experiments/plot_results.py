import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

parser = argparse.ArgumentParser()
parser.add_argument("--results", required=True)
args = parser.parse_args()
root = Path(args.results)
data = pd.concat([pd.read_csv(p) for p in root.glob("trajectory_seed_*.csv")], ignore_index=True)
sns.set_theme(context="paper", style="whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, metric, label in zip(axes, ["cumulative_regret", "jain_reward_fairness", "parameter_error"], ["Cumulative regret", "Jain reward fairness", "Parameter error"]):
    sns.lineplot(data=data, x="round", y=metric, hue="method", errorbar=("ci", 95), ax=ax, legend=ax is axes[0])
    ax.set_ylabel(label)
fig.tight_layout()
fig.savefig(root / "bandit_results.pdf", bbox_inches="tight")
fig.savefig(root / "bandit_results.png", dpi=300, bbox_inches="tight")
final = data.sort_values("round").groupby(["method", "seed"]).tail(1)
summary = final.groupby("method").agg(reward_mean=("cumulative_reward", "mean"), reward_std=("cumulative_reward", "std"), regret_mean=("cumulative_regret", "mean"), regret_std=("cumulative_regret", "std"), fairness_mean=("jain_reward_fairness", "mean"), parameter_error_mean=("parameter_error", "mean"), communication_mean_bytes=("communication_bytes", "mean"), runtime_mean_seconds=("runtime_seconds", "mean"), seeds=("seed", "nunique"))
summary.to_csv(root / "summary.csv")
print(summary.to_string())

