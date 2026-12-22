# Experiment log

## Validation — 2026-12-22

Windows, Python 3.11.1, CPU; NumPy 1.26.4 and pandas 2.2.3.

```text
set PYTHONPATH=src&& ruff check src tests
All checks passed!

set PYTHONPATH=src&& pytest -q
4 passed in 0.98s
```

## Five-seed smoke study — 2026-12-22

```text
set PYTHONPATH=src&& python experiments/run_seeds.py --config configs/smoke.yaml --seeds 1 2 3 4 5
python experiments/plot_results.py --results results/smoke
```

Final mean ± sample SD:

| Method | Reward | Regret | Jain fairness | Parameter error | Communication bytes |
|---|---:|---:|---:|---:|---:|
| Local | 1062.4 ± 207.7 | 1120.6 ± 145.9 | 0.7985 | 0.5781 | 0 |
| Centralized | 1209.1 ± 315.4 | 974.7 ± 134.3 | 0.7453 | 0.6395 | 0* |
| Federated | 1267.2 ± 342.5 | 917.4 ± 128.9 | 0.7487 | 0.6163 | 60,480 |
| Trust-weighted | 1480.6 ± 307.2 | 701.2 ± 115.2 | 0.7623 | 0.2481 | 60,480 |

`*` Centralized raw-interaction communication is deliberately not estimated by the sufficient-statistic counter and must not be interpreted as zero deployment cost. Mean final trust in the trust-weighted run was 0.4632 ± 0.0854 for reliable clients and 0.0533 ± 0.0073 for unreliable clients.

## Unreliable-client ablation — 2026-12-22

```text
set PYTHONPATH=src&& python experiments/run_ablations.py --config configs/smoke.yaml --seeds 1 2 3 4 5
python experiments/plot_results.py --results results/smoke_unreliable_0
python experiments/plot_results.py --results results/smoke_unreliable_0.25
```

With no unreliable clients, final regret was 618.2 ± 122.9 for uniform federation and 617.2 ± 126.0 for trust weighting. With 25% unreliable clients, the corresponding values were 917.4 ± 128.9 and 701.2 ± 115.2. Local learning was best in the no-corruption condition (115.6 ± 15.7 regret), showing negative transfer from sharing under heterogeneity. These five-seed synthetic findings are descriptive smoke results, not a robustness theorem or general superiority claim.

