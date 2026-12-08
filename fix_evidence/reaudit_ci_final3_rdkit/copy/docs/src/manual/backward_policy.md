# Backward Policy

The backward policy `P_B(s | s')` is a distribution over the STATES `s` from which one action
reaches `s'`. It enters Trajectory Balance, Detailed Balance, Sub-trajectory Balance and
Trajectory Likelihood Maximization as `sum log P_B` along a trajectory, and its defining
invariant is

$$\sum_{s \in \mathrm{parents}(s')} P_B(s \mid s') = 1.$$

This page describes what the package implements. An earlier version of it said that backward
policies were not implemented, showed a per-edge sigmoid and a Trajectory Balance loss without
any backward term; none of that described the code.

## Building a model with one

```julia
model = create_gflownet(initial_state, all_actions; state_dim, hidden_dim = 64,
                        include_backward = true)
```

Every factory takes the same keyword: `create_grid_world_gflownet`,
`create_molecular_design_model`, `create_mogfn_gflownet`.

Through `train_gflownet`, `DETAILED_BALANCE`, `SUB_TRAJECTORY_BALANCE` and
`TRAJECTORY_LIKELIHOOD_MAXIMIZATION` are refused on a model without a backward policy, with an
`ArgumentError` that names the missing part. `TRAJECTORY_BALANCE` trains with or without one.

## How `P_B` is computed

`compute_backward_probability(policy, child, parent, params, states, all_actions)` returns
`P_B(parent | child)`. The child is the second argument.

1. The parent set is `backward_parent_states(child, all_actions)`: the domain's answer through
   `enumerated_parents`, or else through `find_parent_for_action` for each action.
2. A state that is not a parent of the child gets `0.0`.
3. One parent: exactly `1.0`. `P_B` is a definition there, not a learned quantity.
4. No parent known: `1.0` as well. That is right only where every state has one parent; see
   [Without a backward policy](#without-a-backward-policy).
5. Several parents: one logit per parent from the network on the features of the pair,
   `[features(child); features(parent)]`, and a softmax over the parents.

The softmax in step 5 is what makes the invariant hold. An independent sigmoid per edge, which
this function used to apply, cannot sum to 1 except by coincidence: measured sums were 1.1967 to
1.2922 on states with several parents and 0.51 to 0.68 on states with one.

### The network

`create_backward_policy(state_dim, hidden_dim, rng)` builds
`Dense(2 * state_dim => hidden_dim, tanh)`, `Dense(hidden_dim => hidden_dim, tanh)`,
`Dense(hidden_dim => 1)`: it scores one (child, parent) pair and returns one logit. A custom
network must keep that contract, `BackwardPolicy(net)` with `net` taking `2 * state_dim`
inputs and returning one logit; the softmax stays in `compute_backward_probability`.

A model has one optimiser and one learning rate. A separate learning rate for the backward
policy is not supported.

## Without a backward policy

Every loss that reads `P_B` then takes it uniform over the parent set,
`1 / |parents(s')|`, which is a valid fixed `P_B`: Trajectory Balance holds for any normalised
`P_B`, and the terminal law does not depend on which one is used.

Measured on lattice molecular design at `lattice_size = 2`, exact law of the trained policy by
dynamic programming, 600 iterations (`test/theory/test_parallel_edges.jl`): Trajectory Balance
is 0.0017 from the uniform target law on an instance where every state has one parent and
0.0034 on one where 24 of the 197 states have two. On that second instance with a learned
`P_B` it is 0.0019, and Detailed Balance on the recursive flow, which uses the uniform
fallback, is 0.0012.

Where a domain names NO parents the fallback is `P_B = 1` on every edge, which is right only
when every state has one parent. Otherwise a trajectory objective converges to
`n(x) R(x) / sum_y n(y) R(y)`, with `n(x)` the number of action orders that reach `x`:
measured on the 8-fragment molecular instance, TV 0.1965 from `R / Z`. `train_gflownet` warns
when it finds that case at training entry. A domain names its parents through
`find_parent_for_action` (grid world, causal discovery, active learning, lattice molecular
design) or through `enumerated_parents` (the fragment domain, which records its edges as they
are sampled); see
[Policies](../api/policies.md#Backward-parents-and-parallel-edges).

## Checking one

```julia
validate_backward_policy_normalization(model, state, model.all_actions; tolerance = 1e-3)
```

returns `(; is_normalized, total_prob, parent_states, status)`:

| `status`                 | meaning                                                        | `is_normalized` |
|:-------------------------|:---------------------------------------------------------------|:----------------|
| `:normalized`            | the sum is within `tolerance` of 1                             | `true`          |
| `:violated`              | the sum is outside `tolerance`; `total_prob` says by how much  | `false`         |
| `:source_state`          | `state` is the model's initial state, which has no parents     | `true`          |
| `:no_parent_enumeration` | no parents are known for a state that is not the initial one: unverifiable, not satisfied | `false` |
| `:no_backward_policy`    | nothing learned to check; the uniform fallback is normalised by construction | `true` |

One limit of the check: a domain that names some of a state's parents gets a sum of 1 over
those, so it can detect a missing parent enumeration, not a partial one.

`validate_backward_policy_consistency(model, trajectories)` runs the same check on every state
of a batch and reports the states it could not check as a count of their own, never as passes.

## Preferences

`create_mogfn_gflownet(...; include_backward = true)` builds a backward policy whose input is
`[features(child); features(parent); embedding of the preference]`, of width
`2 * state_dim + preference_dim`. Only the `MULTI_OBJECTIVE_TB` loss calls it; the generic
`compute_backward_probability` cannot, since it feeds the network two feature vectors.

## Cost

Not benchmarked on its own. The one measured figure is Sub-trajectory balance, which evaluates
the flow and the backward networks for every state of every window: on lattice molecular design
it takes seconds per iteration where Trajectory Balance takes tens of milliseconds
(batch 32). Trajectory Balance evaluates the backward network once per parent per transition.

## Limitations

1. One network evaluation per parent per transition, on the features of the pair.
2. Normalised over the parent set the domain names, and no other.
3. On a cyclic state graph a backward walk is never absorbed at the initial state, so no
   parent-set distribution gives a finite flow: `DETAILED_BALANCE` and `FLOW_MATCHING` are
   refused at the training entry there. See [Non-acyclic graphs](../extensions/non_acyclic.md).

## See also

- [Training Objectives](objectives.md)
- [Policies](../api/policies.md), which documents `backward_parent_states`,
  `compute_backward_probability` and the parallel edges a backward probability interacts with.
