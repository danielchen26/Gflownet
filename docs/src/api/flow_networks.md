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
cycles. Only the graph can be built: the two functions that used to be exported next to it,
`cyclic_trajectory_balance_loss` and `sample_cyclic_trajectory`, never ran (they read fields no
model has) and are now unexported stubs that refuse with a reason.

```@autodocs
Modules = [GFlowNet]
Order = [:type, :function]
Filter = t -> t in (CyclicFlowNetwork, create_cyclic_network)
```
