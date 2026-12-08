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

## States and actions

`get_applicable_actions` filters an action space with `is_applicable`. The other functions
compute with, or check, states, actions and trajectories.

```@autodocs
Modules = [GFlowNet]
Order = [:function]
Filter = t -> t in (state_to_features, get_applicable_actions, is_applicable, apply_action, compute_next_state, is_terminal_state, reward, find_parent_for_action, is_valid_transition, is_valid_backward_transition, is_valid_trajectory, validate_trajectory_step, filter_valid_trajectories)
```
