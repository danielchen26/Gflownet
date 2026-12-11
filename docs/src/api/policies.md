# Policies

The forward policy `P_F` chooses the next action. The backward policy `P_B` gives the
probability of each parent of a state; `DETAILED_BALANCE`,
`TRAJECTORY_LIKELIHOOD_MAXIMIZATION` and `SUB_TRAJECTORY_BALANCE` need it.

```@autodocs
Modules = [GFlowNet]
Order = [:type, :function]
Filter = t -> t in (ForwardPolicy, BackwardPolicy, GaussianPolicy, create_forward_policy, create_backward_policy, create_gaussian_policy, forward_probability, forward_action_probabilities, forward_transition_probability, compute_forward_logits, backward_transition_probability, compute_backward_probability, compute_flow_logits)
```

## Sampling

```@autodocs
Modules = [GFlowNet]
Order = [:type, :function]
Filter = t -> t in (SamplingConfig, create_default_sampling_config, create_exploration_sampling_config, create_greedy_sampling_config, sample_trajectory, sample_trajectory_batch, sample_forward_action, sample_action_from_policy, sample_backward_trajectory, sample_backward_trajectories_from_terminals, sample_continuous_action, sample_mogfn_trajectory, sample_mogfn_action, sample_initial_state, get_initial_state_distribution, benchmark_sampling)
```

## Backward parents and parallel edges

Forward policies normalize their logits over actions whose execution advances the state
or terminates the trajectory. Actions that leave a nonterminal state unchanged receive
zero probability. The same support is used for sampling, training, and state-transition
probabilities. Temperature and ε change the exploration distribution during sampling.

Every objective that reads a backward probability needs the parent set of a state, and
`P_B` is a distribution over parent STATES. `GFlowNet.backward_parent_states` returns that
set. It reads `enumerated_parents` or the distinct parents in `enumerated_in_edges`,
then falls back to the per-action query `find_parent_for_action`. If the domain provides
no parent enumeration, a replayable edge uses the tree convention `P_B = 1`. That
reading is right only where no state has several parents. Where one does, an objective
without its `log P_B` term converges to a law proportional to `n(x) R(x)`, with `n(x)` the
number of action orders that reach `x`. On the 3x3 grid the law tests use, with its one cell of
reward 10, that law has partition function 78 where the true one is 19 (both enumerated in
`test/theory/enumerate.jl`).

An answer is kept when `is_applicable(action, parent)` and
`apply_action(action, parent) == target`, and a state the domain cannot be in can satisfy
both. `P_B` puts part of its mass on such a state and the sampled law is biased, so
`train_gflownet` refuses a model with a parent its initial state cannot reach
(`GFlowNet.check_root_initial_state`). See
[Backward Policy](../manual/backward_policy.md#Parents-the-initial-state-cannot-reach).

A domain whose actions carry no record of the state they came from cannot answer
`find_parent_for_action`. It can still name the parent set:

- `record_transition` is called for every edge the samplers and the losses see. A domain
  that records them, and answers `enumerated_parents` from the record, gets uniform-over-
  parents `P_B` over the parents seen so far (`parent_enumeration_mode` returns
  `:discovered`), or over the complete set when it can enumerate its DAG (`:exact`). The
  fragment molecular domain does both; see
  `GFlowNet.enable_molecular_parents!` there.
- `enumerated_in_edges` names the incoming edges as `(parent, action)` pairs. It is what
  `parallel_actions` reads; without it that function takes the answer from `apply_action`
  itself, which is exact for every domain and costs one call per applicable action.

**Parallel edges.** Two actions can take one state to the same one -- lattice molecular
design at `lattice_size = 2` has eight per element. A trajectory objective that reads the
probability of the action taken asks every one of those trajectories for the whole flow of
the transition, each with the same backward factor, and no policy can satisfy that: measured
on that domain, against `lattice_size = 1` with the same states and the same rewards, the
sampled law went from TV 0.0009 to 0.3107 from `R/Z` under Trajectory Balance. The
trajectory-level objectives therefore read the probability of the TRANSITION, the sum over
`parallel_actions`, which is what the state graph says and what the sampled law depends on.
The flow recursions sum over distinct children for the same reason, and so do
`validate_flow_conservation` and `flow_analysis`. All of this changes nothing on a domain
without parallel edges, which is every other domain in the package. On that lattice domain
with atoms only every state has one parent, so `P_B` is 1 whether learned or uniform; with one
bond allowed some states have two, and the law is asserted there with both (0.0034 and 0.0019
from the uniform target).

```@autodocs
Modules = [GFlowNet]
Order = [:function]
Filter = t -> t in (GFlowNet.backward_parent_states, enumerated_parents, enumerated_in_edges, record_transition, parent_enumeration_mode, parallel_actions)
```

`test/theory/test_parallel_edges.jl` holds the objectives to `R(x) / Z` on the parallel-edge
domain, and `test/core/policies/test_parallel_edges_hook.jl` pins the residual arithmetic.

## States and actions

`get_applicable_actions` filters an action space with `is_applicable`. The other functions
compute with, or check, states, actions and trajectories.

```@autodocs
Modules = [GFlowNet]
Order = [:function]
Filter = t -> t in (state_to_features, get_applicable_actions, is_applicable, apply_action, compute_next_state, is_terminal_state, reward, find_parent_for_action, is_valid_transition, is_valid_backward_transition, is_valid_trajectory, validate_trajectory_step, filter_valid_trajectories)
```
