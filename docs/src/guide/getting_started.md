# Getting Started

## Installation

Requires Julia 1.11 or newer.

```julia
using Pkg
Pkg.develop(url = "https://github.com/danielchen26/Gflownet.git")
Pkg.instantiate()
```

`Pkg.instantiate()` resolves the dependencies on your machine, since no `Manifest.toml` is
tracked. The [README](https://github.com/danielchen26/Gflownet) describes what else the
first run sets up.

## A first model

A GFlowNet learns to draw terminal states with probability proportional to their reward.
A domain is a state type, an action type and a few functions on them. The counter below
starts at 0, can be incremented up to 5 and finished at any count above 0, and a finished
counter of count `k` has reward `k`. A perfect sampler therefore finishes at `k` with
probability `k / 15`.

```julia
using GFlowNet, Random

struct Counter <: AbstractState
    count::Int
    done::Bool
end
struct Increment <: AbstractAction end
struct Finish <: AbstractAction end

GFlowNet.is_applicable(::Increment, s::Counter) = !s.done && s.count < 5
GFlowNet.is_applicable(::Finish, s::Counter) = !s.done && s.count > 0
GFlowNet.apply_action(::Increment, s::Counter) = Counter(s.count + 1, false)
GFlowNet.apply_action(::Finish, s::Counter) = Counter(s.count, true)
GFlowNet.is_terminal_state(s::Counter) = s.done
GFlowNet.state_to_features(s::Counter) = Float32[s.count / 5, s.done]
GFlowNet.reward(s::Counter) = s.done ? Float64(s.count) : 0.0
```

`is_applicable` and `apply_action` say which actions a state allows and what each one
does. `state_to_features` is the input of the policy network. `reward` is 0 for a state
that is not terminal.

`create_gflownet` builds a model for the domain, `TrainingConfig` says how to train it,
and `train_gflownet` returns the loss of every iteration. `sample_trajectory` then draws
from the trained policy.

```julia
Random.seed!(1)
model = create_gflownet(Counter(0, false), AbstractAction[Increment(), Finish()];
                        state_dim=2, hidden_dim=16)
config = TrainingConfig(n_iterations=200, batch_size=32)
history = train_gflownet(model, config)

trajectories = [sample_trajectory(model) for _ in 1:1000]
counts = [t.states[end].count for t in trajectories]
[count(==(k), counts) for k in 1:5] / 1000
```

On an Apple M4 Max with Julia 1.12.4, in two runs, the last line returned
`[0.066, 0.118, 0.219, 0.24, 0.357]`, against the exact
`[0.067, 0.133, 0.2, 0.267, 0.333]`. Training samples from Julia's global random number
generator and the seed is set before the model is built.

## Training options

`TrainingConfig` takes one of eight objectives. [Training](../api/training.md) lists them
with what each needs. Three need a component that a model does not have by default:

- `DETAILED_BALANCE` balances each transition, `P_F(s'|s) F(s) = P_B(s|s') F(s')`, and
  needs a backward policy: `create_gflownet(...; include_backward=true)`.
- `FLOW_MATCHING` needs a flow estimator: `include_flow_estimator=true`.
- `SUB_TRAJECTORY_BALANCE` needs both.

Without the component, `train_gflownet` stops before the first iteration with an
`ArgumentError` that names it. `use_replay_buffer=true` trains partly on trajectories
drawn earlier in the run.

`Z` is learned as a parameter by default (`LEARNABLE_ESTIMATION`). `SIMPLE_ESTIMATION`
fixes `Z = 1` and is correct only when the rewards of the terminal states sum to 1, which
the counter's do not.

## Next Steps

- The [core concepts](core_concepts.md) and the
  [mathematical background](mathematical_background.md)
- The [training objectives](training_objectives.md)
- The [examples](https://github.com/danielchen26/Gflownet/tree/main/examples); the grid
  world checks its sampler against the exact law
