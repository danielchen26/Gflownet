# Models and the Partition Function

`create_gflownet` builds a model for a domain of your own. The other functions below
build one for a domain the package ships.

`partition_function_method` decides how `Z` is handled. It is a keyword of
`create_gflownet`, `create_grid_world_gflownet`, `create_molecular_design_model` and
`TrainingConfig`, and defaults to `LEARNABLE_ESTIMATION` in all four: `log Z` is learned
as a parameter, read after training as `exp(model.parameters.log_Z)`. `SIMPLE_ESTIMATION`
fixes `Z = 1`, which satisfies trajectory balance only when the rewards of the terminal
states sum to 1.

```@autodocs
Modules = [GFlowNet]
Order = [:type, :function]
Filter = t -> t in (PartitionFunctionMethod, create_gflownet, create_grid_world, create_grid_world_gflownet, create_molecular_design_model, create_mogfn_gflownet, create_multi_start_gflownet, create_reaction_gflownet)
```

## Evaluating and checking `Z`

`partition_function(model)` computes `Z = F(s₀)` by recursive flow conservation. On a
model without a backward policy it equals the sum of the rewards of the reachable terminal
states, so it is the exact `Z` of the domain and does not depend on training.

```@autodocs
Modules = [GFlowNet]
Order = [:function]
Filter = t -> t in (partition_function, compute_flow_estimate, create_z_network, validate_z_learning, validate_z_gradients, validate_z_mathematical_properties)
```
