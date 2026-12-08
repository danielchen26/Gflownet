# Feature Acquisition Benchmark Analysis Report

## 📊 Executive Summary

This report compares three selection strategies on simulated data.

**No GFlowNet is trained by the script that wrote this report.** The row labelled
"GFlowNet (simulated)" and the learning curve below are computed from a fixed formula;
they are the same on every run and are not evidence about GFlowNets. Several columns of
the strategy-metrics table are fixed guesses for every strategy.

### Key Findings

- **Best performing strategy**: Greedy (100.0% success rate)
- **Problem complexity**: 10 experiments, 8 features, 5 measurement budget
- **Ground truth best experiment value**: 0.2

## 📈 Strategy Performance Comparison

| Strategy | Success Rate | Mean Reward | Avg Measurements | Max Reward |
|----------|--------------|-------------|------------------|------------|
| Greedy | 100.0% | 0.0 | 5.0 | 0.0 |
| Random | 83.0% | 0.002 | 4.9 | 0.14 |
| Entropy | 100.0% | 0.0 | 5.0 | 0.0 |
| GFlowNet (simulated) | 71.7% | 0.53 | 3.5 | 0.777 |

## 🧠 Simulated Curve (No Model Was Trained)

- **Initial performance**: 31.5% success rate
- **Final performance**: 71.7% success rate  
- **Improvement**: +40.2 percentage points
- **Points on the curve**: 10 (generated, not measured)

### Generated Curve
- Iteration 200: 31.5% success, 0.289 mean reward
- Iteration 600: 47.8% success, 0.387 mean reward
- Iteration 1000: 64.5% success, 0.487 mean reward
- Iteration 1400: 62.3% success, 0.474 mean reward
- Iteration 1800: 64.8% success, 0.489 mean reward

## 🔍 Strategy Analysis

### Random Strategy
- **Performance**: Baseline random selection
- **Use case**: Lower bound comparison
- **Efficiency**: Poor, as expected for random selection

### Greedy Strategy  
- **Performance**: Measures features of the highest-value experiment (it is given the true values)
- **Use case**: What a policy with perfect information about the values would do
- **Efficiency**: It never stops early, so with the default weights its reward is always 0

### Entropy Strategy
- **Performance**: Measures the feature ranked highest by a fixed importance table
- **Use case**: Heuristic. The table is built from the TRUE experiment values, which an acquisition policy would not know
- **Efficiency**: Like greedy, it never stops early, so with the default weights its reward is always 0

### GFlowNet (simulated)
- **Performance**: A curve from a fixed formula, not a measurement
- **Use case**: Placeholder for a trained GFlowNet, which this script does not have

## 🎯 Problem Characteristics

### Experiment Distribution
- **Total experiments**: 10
- **Value range**: [0.002, 0.2]
- **Top 30% threshold**: 0.171

### Challenge Level
- **Measurement budget**: 5 out of 80 possible
- **Budget utilization**: 6.2% of total feature space
- **Search complexity**: High dimensional sparse reward problem

## 📋 Recommendations

### For Practitioners
1. **Nothing in this report is evidence about GFlowNets**: no model was trained
2. **The entropy strategy is given the true experiment values** here, so this run says nothing about entropy methods without them
3. **Problem scale** significantly impacts strategy effectiveness

### For Researchers  
1. **Investigate larger problem sizes** to test scalability
2. **Add noise robustness** testing for real-world applicability
3. **Compare with active learning** methods from literature

## 🔗 Files Generated

- `strategy_comparison.png`: Visual comparison of all strategies
- `efficiency_analysis.png`: Reward vs measurement trade-offs
- `gflownet_training.png`: The simulated curve
- `ground_truth_comparison.png`: True experiment value distribution
- `strategy_performance_data.csv`: Quantitative comparison metrics
- `*_detailed_results.csv`: Per-trial results for statistical analysis

---

*Report generated on 2026-12-07T22:38:12.672*
