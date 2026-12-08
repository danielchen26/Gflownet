# Utilities

## Validation

```@autodocs
Modules = [GFlowNet]
Order = [:function]
Filter = t -> t in (validate_model_parameters, validate_neural_network_input, validate_neural_network_output, validate_numerical_array, validate_policy_output, validate_state_features, validate_reward, validate_state_for_policy, validate_policy_consistency, validate_backward_policy_consistency, validate_backward_policy_normalization, monitor_backward_policy_learning, safe_model_call)
```

## Analysis

```@autodocs
Modules = [GFlowNet]
Order = [:function]
Filter = t -> t in (kl_divergence, mutual_information, entropy_estimator, estimate_log_terminal_probability, analyze_state_space, explore_state_space, count_reachable_states, analyze_trajectory_diversity, analyze_trajectories_visual, analyze_grid_world_results, analyze_objective_components)
```

## Molecules

```@autodocs
Modules = [GFlowNet]
Order = [:function]
Filter = t -> t in (create_initial_molecule_state, reaction_state_dim)
```

## Plots

```@autodocs
Modules = [GFlowNet]
Order = [:function]
Filter = t -> t in (plot_trajectory, plot_multiple_trajectories, plot_reward_distribution, plot_state_visitation)
```

## Reports

```@autodocs
Modules = [GFlowNet]
Order = [:type, :function]
Filter = t -> t in (ReportData, add_section!, add_table!, add_plot!, add_metrics!, generate_html_report, save_html_report)
```
