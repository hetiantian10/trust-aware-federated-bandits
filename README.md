# Trust-Aware Federated Bandits

A reproducible simulation study of independent linear contextual-bandit agents sharing sufficient statistics under heterogeneous, drifting environments and unreliable client reports. It compares local LinUCB, a centralized LinUCB baseline, uniform federated aggregation, and an explicitly heuristic trust-weighted aggregation variant.

This project is independent from unpublished TWAPPA-FRL research. It contains only public LinUCB/federated-bandit ideas and a documented educational trust heuristic. It does not implement, describe, or claim results from confidential work.

## Contextual bandits, not general reinforcement learning

At round `t`, client `i` observes feature vectors `x[t,i,a]` for available actions, chooses one action, and observes only its immediate reward. There are no state transitions, delayed returns, policies over trajectories, or Bellman equations. This one-step partial-feedback setting is a contextual bandit, not multi-step reinforcement learning.

The simulator uses linear expected rewards:

```text
E[r(t,i,a) | x] = x(t,i,a)^T theta_i(t),
```

where client parameters and context means differ. At a configured change point, `theta_i(t)` shifts. Because the simulator knows every expected action reward, regret is measured against the per-round oracle action `argmax_a x^T theta_i(t)` without exposing that oracle information to learners.

## Methods

LinUCB maintains ridge-regularized sufficient statistics

```text
A = lambda I + sum x x^T,  b = sum x r,  theta_hat = A^-1 b
UCB(x) = x^T theta_hat + alpha sqrt(x^T A^-1 x).
```

- `local`: each client learns alone; no communication.
- `centralized`: one agent receives every reported interaction immediately. It is an optimistic knowledge-sharing baseline, not a deployable privacy design.
- `federated`: clients upload `Delta A_i, Delta b_i` periodically; the server sums them and broadcasts cumulative global statistics.
- `trust_weighted`: the same protocol, but weights each uploaded interval by an online reliability score.

For client `i`, the trust heuristic tracks an exponential moving average of squared pre-update residuals using only rewards already observed during training:

```text
e_i <- beta e_i + (1-beta) (reported_r - x^T theta_hat_i)^2
w_i = max(w_min, exp(-e_i / tau)).
```

The server adds `w_i Delta A_i` and `w_i Delta b_i`. Trust never accesses oracle rewards, future interactions, test/evaluation outcomes, or other held-out metrics, preventing evaluation leakage. The heuristic may wrongly penalize honest clients under severe heterogeneity or drift. It has no Byzantine-robustness proof, no convergence theorem here, and **provides no privacy guarantee**.

Unreliable clients are selected before simulation and probabilistically submit sign-flipped/scaled rewards; actual environment reward and regret remain evaluated on uncorrupted latent outcomes. This is a controlled fault model, not a comprehensive adversary.

## Reproduce

```bash
python -m venv .venv
.venv/Scripts/activate  # Windows; source .venv/bin/activate on Linux/macOS
pip install -e .[test]
ruff check src tests
pytest -q
python experiments/run_seeds.py --config configs/smoke.yaml --seeds 1 2 3 4 5
python experiments/plot_results.py --results results/smoke
```

Larger run and an unreliable-client ablation:

```bash
python experiments/run_seeds.py --config configs/main.yaml --seeds 1 2 3 4 5
python experiments/run_ablations.py --config configs/main.yaml --seeds 1 2 3 4 5
```

## Outcomes and uncertainty

CSV trajectories record cumulative reward/regret, mean/worst-client regret, regret dispersion, Jain reward fairness, parameter error to the mean current environment parameter, communication bytes, runtime, and reliable/unreliable trust means. Per-client CSV files support subgroup analysis. Plots show 95% bootstrap confidence intervals across seeds; summaries report sample standard deviations.

Communication counts bidirectional sufficient-statistic payload only approximately as one `(d x d)` matrix and one `d` vector per client synchronization (8-byte floats). It excludes headers, transport, broadcasts, and centralized raw-data traffic. Runtime is hardware-specific.

## Threat model and limitations

The server is honest in aggregation. Unreliable clients corrupt reported scalar rewards but do not forge contexts, matrices, identities, timing, or collude. Trust scores are visible to the simulator/server. Sybil attacks, adaptive adversaries, secure aggregation, partial participation, delayed/asynchronous messages, privacy leakage from sufficient statistics, and production safety are out of scope.

Linear realizability, fixed action count, Gaussian noise, synchronized full participation, and a single abrupt drift are strong simplifications. Trust residuals conflate unreliability with non-IID data, exploration, noise, and genuine drift. Jain fairness on possibly negative rewards requires a documented nonnegative shift and should be complemented by regret dispersion. The centralized learner can be harmed by heterogeneity because it fits one shared parameter. No differential privacy is implemented or claimed; adding DP requires a defined privacy unit, sensitivity control, a correct mechanism, and composition accountant.

## References

1. Li, Chu, Langford, and Schapire. “A Contextual-Bandit Approach to Personalized News Article Recommendation.” WWW, 2010.
2. Chu, Li, Reyzin, and Schapire. “Contextual Bandits with Linear Payoff Functions.” AISTATS, 2011.
3. Li and Wang. “Asynchronous Upper Confidence Bound Algorithms for Federated Linear Bandits.” AISTATS, 2022.
4. He et al. “A Simple and Provably Efficient Algorithm for Asynchronous Federated Contextual Linear Bandits.” NeurIPS, 2022.

The synchronous full-statistic aggregation and trust heuristic here are simplified educational constructions, not claimed reproductions of those algorithms.

## Disclosure

Initial code and documentation were AI-assisted and locally reviewed. Only results present in `results/` and commands recorded in `docs/EXPERIMENT_LOG.md` were executed. No novelty claim is made. MIT licensed.

