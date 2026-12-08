# Active Learning with GFlowNets

This document provides a comprehensive explanation of the Active Learning example implemented using Generative Flow Networks (GFlowNets).

> **What the script implements.** `active_learning.jl` keeps the problem small enough that
> the target distribution can be computed exactly: a batch is scored by the largest value
> among its experiments, and the GFlowNet is trained to draw batches in proportion to that
> score. It does not model information gain, diversity or measurement cost. Those are
> described below as background, not as features of the example.

## Conceptual Overview

Active learning is a paradigm in machine learning where an algorithm intelligently selects the most informative data points to label or experiments to perform, optimizing the learning process with minimal resources. This approach is particularly valuable in domains where data acquisition is expensive, time-consuming, or resource-intensive, such as scientific experimentation, clinical trials, or sensor deployment.

This task is well-suited for GFlowNets because:

1. The space of possible experiment combinations is vast and discrete
2. The value of a batch can depend on the whole batch, not just on individual experiments
3. We want to balance exploration (diverse experiments) and exploitation (informative experiments)
4. The reward function can incorporate multiple objectives like information gain and cost

In the example, a batch is selected from a pool of experiments that each have a value; the batch is worth the largest value in it.

## Mathematical Framework

### Experimental Design State Space

The state space consists of every ordered selection of distinct experiments from a pool of $n$ available experiments, with at most $k$ experiments in a selection. The order is the order in which the experiments were selected. It makes the state graph a tree: every state has exactly one parent, so no state can be reached by two action sequences.

Formally, the state space is:
$$\mathcal{S} = \{(e_1, \dots, e_m) : e_i \in \{1, 2, \ldots, n\} \text{ all distinct}, \ m \leq k\}$$

### Action Space

The action space for active learning includes:
- $\mathcal{A}_{\text{select}}$: Select a specific experiment from the available pool
- $\mathcal{A}_{\text{terminate}}$: Declare the experiment selection as complete

### Information-Theoretic Reward Function

The key challenge in active learning is defining an appropriate reward function that captures the information value of experiments. Common approaches include:

1. **Expected Information Gain:**
   $$R_{\text{info}}(s) = H(Y) - \mathbb{E}_{y_s}[H(Y | Y_s = y_s)]$$
   where $H$ is the entropy and $Y_s$ represents the outcomes of experiments in set $s$.

2. **Mutual Information with Model Parameters:**
   $$R_{\text{MI}}(s) = I(Y_s; \Theta) = H(\Theta) - \mathbb{E}_{y_s}[H(\Theta | Y_s = y_s)]$$
   where $\Theta$ represents model parameters.

3. **Bayesian Experimental Design:**
   $$R_{\text{BED}}(s) = \mathbb{E}_{y_s}[D_{KL}(p(\theta | y_s, D) || p(\theta | D))]$$
   which measures the expected KL divergence between posterior and prior distributions.

In practice, these information-theoretic measures are often approximated for computational efficiency.

### Balancing Exploration and Exploitation

A good active learning strategy must balance:
- **Exploitation:** Selecting experiments likely to yield high-value information
- **Exploration:** Ensuring diversity in the selected experiments

GFlowNets naturally handle this trade-off by sampling experiment sets with probability proportional to their reward, which incorporates both factors.

## Implementation Details

### Experiment State Representation

```julia
struct ExperimentState <: GFlowNet.AbstractState
    experiments::Vector{Int}  # Indices of selected experiments
    max_experiments::Int      # Maximum number of experiments allowed
    is_terminal::Bool         # Whether experiment selection is complete
end
```

### Action Types

```julia
abstract type ExperimentAction <: AbstractAction end

struct SelectExperimentAction <: ExperimentAction
    experiment_idx::Int  # Index of experiment to select
end

struct TerminateExperimentAction <: ExperimentAction end
```

Selecting is allowed while the batch has fewer than `max_experiments` experiments and the
experiment is not already in it. Terminate is allowed once at least one experiment is
selected. Both actions are created by `GFlowNet.create_experiment_actions(n_experiments)`.

### Feature Representation

The script converts a state (the selected experiments) into the feature vector the policy
network reads. It holds a one-hot vector of the selected experiments, the fraction of the
batch that is filled, and a flag for terminal states:

```julia
function GFlowNet.state_to_features(state::GFlowNet.ExperimentState)
    selected = zeros(Float32, N_EXPERIMENTS)
    for exp_idx in state.experiments
        selected[exp_idx] = 1.0f0
    end
    return vcat(selected,
                Float32(length(state.experiments) / MAX_EXPERIMENTS),
                Float32(state.is_terminal))
end
```

### Reward Calculation

A batch is scored by its best experiment:

```julia
function GFlowNet.reward(state::GFlowNet.ExperimentState)
    isempty(state.experiments) && return 0.0
    return maximum(EXPERIMENT_VALUES[][state.experiments])
end
```

The experiment's features play no part in the reward; they are used only to simulate the
values. A reward that combined value with diversity or cost, as a real study would, would
also make the target distribution intractable, and the example could no longer check its
sampler against it.

### The Target Distribution

Because the reward ignores the order of the selection, the distribution a perfect GFlowNet
samples from has a closed form. Sort the values ascending, $v_1 \le \dots \le v_n$. A batch
of $k$ experiments whose largest value is $v_i$ takes its other $k-1$ experiments from the
$i-1$ smaller ones, so there are $k! \binom{i-1}{k-1}$ such batches, each with reward $v_i$.
Summing over $i$ and $k$ gives the partition function $Z$ and, with it, every statistic the
script reports: $Z$, the probability that a batch contains the best experiment, the
expected reward of a batch, and the distribution of the batch size. `exact_law` in the
script computes them. The closed form was checked against a sum over every selection of at
most 5 of the 50 experiments when the example was written; `main` fails if the values
`exact_law` gives for the simulated pool are not the documented ones.

`exact_law` also returns the statistics of a terminal state drawn uniformly from all
259,898,500 selections. They are a reference point for reading the table, not a baseline
to beat: an untrained network is not uniform over selections, and a policy uniform over
its applicable actions is not either, because terminating counts as one more action and
puts probability $1 / n$ on every batch size below the maximum.

## What the run checks, and what it finds

The run is seeded. The numbers below are from one run on an Apple M4 Max with Julia
1.12.4; the ranges are from five independent network seeds trained with the same settings.

For the pool the script generates: 259,898,500 selections, $Z = 2.095 \times 10^8$, the
best experiment (#15, value 1.0) is in 0.12351 of the batches a perfect sampler draws,
the expected reward is 0.82951, 0.97910 of the batches have 5 experiments and 0.02048
have 4.

| Statistic | Sampled | Exact | Terminal state drawn uniformly |
|---|---|---|---|
| $Z$ | @@Z@@ | 2.095e8 | |
| Share of batches containing the best experiment | @@P_BEST@@ | 0.12351 | 0.09956 |
| Share whose best value is the runner-up's | @@P_RUNNER@@ | 0.11289 | |
| Mean reward of a batch | @@MEAN@@ | 0.82951 | 0.80608 |
| Share of batches with 5 experiments | @@P_FULL@@ | 0.97910 | 0.97827 |

The script asserts that $Z$ is within 5% of its exact value, the share containing the
best experiment within 0.01 of 0.12351, and the mean reward within 0.01 of 0.82951. At
10,000 draws the binomial standard error of the share is 0.0033. Both bands reject a
terminal state drawn uniformly, which is 0.0240 and 0.0234 from the exact values, and an
untrained model, whose $Z$ is 1. Over the five seeds, $Z$ was within 2.51%, the share
within 0.0053 and the mean reward within 0.0055 of their exact values.

The sampler is close to the law in these statistics and not at it. It almost always fills
the batch: @@P_FULL@@ of the drawn batches have 5 experiments against 0.97910 exactly.

Of the settings, two were chosen by measurement. At 1000 iterations $Z$ was 2.2-5.6% off
its exact value on twelve seeds, beyond the 5% band on two, where 2000 iterations were
within 2.51% on five. With a hidden width of 64 instead of 128 the run was 8-9% faster,
and one of five seeds put the share 0.0140 from its exact value, outside the band.

The partition function is learned (`LEARNABLE_ESTIMATION`). With it fixed at 1
(`SIMPLE_ESTIMATION`) the trajectory balance residual cannot reach zero, because the
batch rewards do not sum to 1.

## Background: Objectives a Real Study Would Use

The sections below describe objectives and metrics from the batch active learning
literature. The example does not implement any of them; its reward is the best value in
the batch, as described above.

### Expected Information Gain

In active learning, we want to select experiments that maximize expected information gain. For a set of experiments $s$ with features $X_s$ and unknown values $Y_s$, the expected information gain is:

$$\text{EIG}(s) = H(Y) - \mathbb{E}_{y_s}[H(Y | Y_s = y_s)]$$

where $H$ denotes the entropy. This can be interpreted as the expected reduction in uncertainty about the target values after observing the outcomes of the selected experiments.

### Batch Selection with Submodularity

When selecting multiple experiments simultaneously (batch selection), we need to account for redundancy between experiments. This is captured by the submodularity property:

$$\text{Gain}(e | s) \geq \text{Gain}(e | s')$$

for all $s \subseteq s'$ and $e \notin s'$, where $\text{Gain}(e | s)$ is the marginal gain of adding experiment $e$ to set $s$.

Maximizing a submodular function is NP-hard, but greedy algorithms achieve a $(1-1/e)$ approximation. GFlowNets offer an alternative approach by sampling diverse, high-value experiment sets.

### Diversity Metrics

To ensure diversity in selected experiments, the literature uses metrics like:

1. **Feature-based diversity:** Measures the coverage of the feature space
   $$\text{Div}_{\text{feature}}(s) = \sum_{i,j \in s, i < j} \|x_i - x_j\|_2$$

2. **Determinant-based diversity:** Uses the determinant of the kernel matrix
   $$\text{Div}_{\text{det}}(s) = \det(K_{s,s})$$
   where $K_{s,s}$ is the kernel matrix of selected experiments.

3. **Coverage-based diversity:** Measures how well the selected experiments cover the entire pool
   $$\text{Div}_{\text{coverage}}(s) = \sum_{j=1}^n \max_{i \in s} \text{sim}(i, j)$$
   where $\text{sim}(i, j)$ is a similarity measure between experiments $i$ and $j$.

## Intuitive Explanation

To understand active learning with GFlowNets intuitively:

1. Imagine you're a scientist with limited resources who needs to select a small set of experiments from a large pool of possibilities.

2. Each experiment has different properties (features) and potential information value, but you don't know the outcomes in advance.

3. You want to select experiments that:
   - Are likely to yield valuable information
   - Are diverse and cover different aspects of the phenomenon
   - Are complementary, avoiding redundant information

4. A traditional approach might select experiments one by one, greedily choosing the most informative at each step.

5. GFlowNets instead learn to sample sets of experiments, with probability proportional to their combined information value and diversity.

The advantage of the GFlowNet approach is that it:
- Considers the value of the entire set, not just individual experiments
- Balances exploitation (high expected value) and exploration (diversity)
- Provides multiple alternative experiment designs, not just a single solution

## Relation to Other Active Learning Methods

GFlowNets offer several advantages compared to other active learning approaches:

1. **Uncertainty Sampling:**
   - Traditional: Selects points with highest model uncertainty (e.g., entropy, margin)
   - GFlowNets: Consider entire sets and their joint information value, not just individual points

2. **Query-by-Committee:**
   - Traditional: Selects points where an ensemble of models disagrees
   - GFlowNets: Learn a distribution over informative experiment sets rather than using fixed heuristics

3. **Expected Model Change:**
   - Traditional: Selects points expected to cause largest model parameter updates
   - GFlowNets: Naturally incorporate expected information gain through the reward function

4. **Greedy Batch Selection:**
   - Traditional: Sequentially selects experiments, potentially missing global optima
   - GFlowNets: Consider complete experiment sets, better handling interdependencies

## Applications of Active Learning GFlowNets

Active learning GFlowNets have potential applications in:

1. **Drug Discovery:** Selecting which compounds to synthesize and test

2. **Materials Science:** Determining which material compositions to experiment with

3. **Environmental Monitoring:** Deciding where to place sensors for maximum information

4. **Clinical Trials:** Designing efficient experimental protocols with minimal patient burden

5. **Robotics:** Selecting informative actions for more efficient learning

## Advanced Concepts: Batch Acquisition Functions

In batch active learning, acquisition functions evaluate the quality of a set of experiments. Common acquisition functions include:

1. **Batch Expected Improvement (qEI):**
   $$\text{qEI}(s) = \mathbb{E}_s[\max(0, \min(y_s) - y_{\text{best}})]$$
   Where $y_{\text{best}}$ is the best observed value so far.

2. **Determinantal Point Process (DPP):**
   $$P(s) \propto \det(L_s)$$
   Where $L_s$ is a kernel matrix capturing both quality and diversity.

3. **Upper Confidence Bound (UCB):**
   $$\text{UCB}(s) = \sum_{i \in s} (\mu_i + \beta \sigma_i)$$
   Where $\mu_i$ and $\sigma_i$ are the predicted mean and standard deviation.

GFlowNets can be viewed as learning a sampling policy over sets, where the probability of sampling a set is proportional to its acquisition value.

## Conclusion

The Active Learning example shows how a GFlowNet can be used to propose experiment batches: it learns to sample batches with probability proportional to their score, so that many good batches are proposed instead of one "best" batch. On this small problem the score is the best value in the batch and the target distribution is known exactly, which is what lets the script check its sampler against it.

This approach is particularly valuable in scientific domains where experiments are costly or time-consuming, allowing researchers to make the most of limited resources and accelerate the discovery process. The ability to generate diverse, high-value experiment designs makes GFlowNets a promising tool for scientific exploration and knowledge discovery. 