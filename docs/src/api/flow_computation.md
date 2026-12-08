# Flow Computation

`flow(model, state)` computes `F(s)`. With the default `RECURSIVE_FLOW` it follows the
flow conservation equation down to the terminal states, where `F` is the reward.

```@autodocs
Modules = [GFlowNet]
Order = [:type, :function]
Filter = t -> t in (FlowComputationMethod, flow, edge_flow, flow_analysis, flow_computation_benchmark, validate_flow_conservation, validate_flow_consistency, validate_balance_conditions, clear_flow_cache!)
```
