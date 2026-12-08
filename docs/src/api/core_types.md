# Core Types

A domain brings a state type and an action type. Everything else on this page is defined
by the package. Each entry is the type's docstring.

## States, actions, trajectories and models

```@autodocs
Modules = [GFlowNet]
Order = [:type]
Filter = t -> t in (AbstractState, AbstractAction, Trajectory, GFlowNetModel, MultiStartGFlowNetModel)
```

## Grid world

```@autodocs
Modules = [GFlowNet]
Order = [:type]
Filter = t -> t in (GridAction, GridState, MoveRight, MoveLeft, MoveUp, MoveDown, Terminate)
```

## Directed acyclic graphs, experiments, molecules and continuous states

```@autodocs
Modules = [GFlowNet]
Order = [:type]
Filter = t -> t in (DAGAction, DAGState, DAGData, AddEdgeAction, RemoveEdgeAction, TerminateDAGAction, ExperimentAction, ExperimentState, ExperimentData, SelectExperimentAction, TerminateExperimentAction, MoleculeState, MoleculeData, AddAtomAction, AddBondAction, TerminateMoleculeAction, ContinuousState, ContinuousAction)
```

## Policies, objectives and training

The policy and training types are documented on the [Policies](policies.md) and
[Training](training.md) pages.

```@autodocs
Modules = [GFlowNet]
Order = [:type]
Filter = t -> t in (TrainingObjective, ObjectiveConfig, BalanceCondition, TrajectoryBalanceVariant, OptimizationMethod, SamplingStrategy)
```
