# Feature acquisition

Run the benchmark from the repository root. The optional last argument selects a directory for the current measurements.

```sh
julia --project=. examples/feature_acquisition/main.jl feature-results
```

The default instance has ten experiments, eight measurable features per experiment and a budget of five measurements per trial. All three policies start with an empty observation mask and receive a feature value only after choosing and paying for that measurement. They use the same generated instance and paired trial seeds. Only the evaluator receives the target experiment values.

- **Random** samples uniformly among legal actions, including stopping after its first measurement.
- **Greedy** selects an experiment with the largest absolute regularised mean of its observed features, sampling ties uniformly.
- **Entropy** estimates the probability that the next measured feature is positive with a Beta(1,1) prior. It selects a legal measurement with the largest Bernoulli predictive entropy. Both heuristics spend the full budget.

The evaluator records the largest true value among the experiments touched and subtracts 0.05 per newly acquired feature, with a reward floor of zero. Success means touching an experiment in the top 30% by value. A hit can thus have zero net reward. The three policies are hand-written. The benchmark does not train a model.

The run writes one trial-level CSV per strategy, the ground-truth values, `strategy_performance_data.csv`, a Markdown report, a hit-rate chart, and heatmaps of actual measurement counts. The plots and table use the same trial records. The tracked `results/` files predate this implementation. They include a formula-generated GFlowNet curve and synthetic metrics. Use a fresh output directory when comparing policies.

## Versioned training examples

The versioned scripts train Trajectory Balance using the current Julia package, learn Z, and evaluate terminal samples. Their input masks and terminal rewards are explicit below. Run them with the root project. A versioned runner accepts an optional output directory and propagates training or rendering errors.

```sh
julia --project=. examples/feature_acquisition/archive/v1/run_v1.jl feature-v1
julia --project=. examples/feature_acquisition/archive/v2/run_v2.jl feature-v2
julia --project=. examples/feature_acquisition/archive/v3/run_v3.jl feature-v3
```

V1 gives the policy an independently sampled initial observation mask with probability 0.2 per cell. V2 starts with an empty mask. In both cases net utility is the best covered experiment's target quality minus the cost of new measurements. V3 starts with a specified fraction of the feature table revealed and measures improvement in the best observed feature value over that initial state, less the cost of new measurements. These three runs use `exp(net utility)` as the positive GFlowNet terminal reward. The modern example scores the best measured feature and keeps its positive reward baseline and floor. Output labels distinguish net utility from terminal reward.

Each run saves its configuration, every training loss and each sampled terminal selection. For at most 10,000 reachable terminal subsets it also saves the independently enumerated target distribution over unique subsets, the sampled distribution, and their empirical total variation. Empirical total variation includes finite-sample noise. Report and visualization scripts accept the output directory of a completed run. Without an argument they generate a fresh run and use those measurements. The old plots and the historical implementation remain available at [the preceding version](https://github.com/danielchen26/Gflownet/tree/d1f64f4da191b9463f9de20a5ae2013a04d1db9f/examples/feature_acquisition).
