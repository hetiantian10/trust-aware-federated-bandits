# Methodology

The primary estimand is paired-seed cumulative-regret difference between uniform and trust-weighted aggregation under a fixed corruption model. Secondary outcomes are reward, worst-client regret, dispersion/fairness, adaptation after drift, parameter error, communication, and runtime.

Random seeds determine environment parameters, contexts, noise, unreliable-client identities, and corruption events before any method runs. Every method receives an independently reconstructed but identical stream for a seed. Learners see only chosen-action feedback. Oracle expected rewards are used exclusively after action selection to score regret.

Recommended ablations vary unreliable fraction, corruption probability/scale, heterogeneity, drift magnitude, synchronization interval, trust temperature/floor/decay, and exploration alpha. Tune on separately designated development seeds; do not select hyperparameters using reported evaluation seeds.

Publication-scale studies should use at least 20 seeds, paired confidence intervals or hierarchical analysis, multiple drift types, partial participation, honest-but-heavy-tailed clients, adaptive attackers, and regret broken out by honest/unreliable clients. Compare robust aggregation alternatives and report cases where trust weighting harms honest heterogeneous clients.

