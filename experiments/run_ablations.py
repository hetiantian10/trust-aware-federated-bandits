"""Run reproducible configuration-level ablations without outcome-dependent tuning."""
import argparse
from copy import deepcopy
from pathlib import Path

import yaml

from tafb.cli import run

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
args = parser.parse_args()
base = yaml.safe_load(Path(args.config).read_text())
for unreliable in (0.0, base["unreliable_fraction"]):
    cfg = deepcopy(base)
    cfg["unreliable_fraction"] = unreliable
    cfg["output_dir"] = f"{base['output_dir']}_unreliable_{unreliable:g}"
    generated = Path(args.config).with_name(f"_generated_unreliable_{unreliable:g}.yaml")
    generated.write_text(yaml.safe_dump(cfg))
    for seed in args.seeds:
        run(str(generated), seed)
    generated.unlink()

