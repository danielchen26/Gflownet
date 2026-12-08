# Flow Estimators and Cyclic Networks

A flow estimator is a network that estimates `F(s)`. A model carries one when it is
created with `include_flow_estimator=true`, and `FLOW_MATCHING` requires it.

```@autodocs
Modules = [GFlowNet]
Order = [:type, :function]
Filter = t -> t in (FlowEstimator, create_flow_estimator, flow_estimate)
```

## Cyclic flow networks

`CyclicFlowNetwork` generalises the DAG-based model to a state graph that may contain
cycles.

```@autodocs
Modules = [GFlowNet]
Order = [:type, :function]
Filter = t -> t in (CyclicFlowNetwork, create_cyclic_network, cyclic_trajectory_balance_loss, sample_cyclic_trajectory)
```
