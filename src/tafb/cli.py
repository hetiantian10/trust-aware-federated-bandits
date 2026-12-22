from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from .simulation import run_method


def run(path: str, seed: int | None = None) -> tuple[Path, Path]:
    cfg = yaml.safe_load(Path(path).read_text())
    if seed is not None:
        cfg["seed"] = seed
    trajectories, clients = [], []
    for method in ("local", "centralized", "federated", "trust_weighted"):
        trajectory, client = run_method(cfg, method)
        trajectories.append(trajectory)
        clients.append(client)
    output = Path(cfg["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    trajectory_path = output / f"trajectory_seed_{cfg['seed']}.csv"
    client_path = output / f"clients_seed_{cfg['seed']}.csv"
    pd.concat(trajectories, ignore_index=True).to_csv(trajectory_path, index=False)
    pd.concat(clients, ignore_index=True).to_csv(client_path, index=False)
    (output / f"config_seed_{cfg['seed']}.json").write_text(json.dumps(cfg, indent=2))
    return trajectory_path, client_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    print(*run(args.config, args.seed), sep="\n")


if __name__ == "__main__":
    main()

