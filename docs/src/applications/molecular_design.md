# Molecular Design with GFlowNets

Molecular design is a challenging task in cheminformatics and drug discovery where the goal is to generate molecules with desired properties. This presents an ideal application for GFlowNets because of the vast, discrete nature of chemical space and the need for diversity in generated structures.

## Why Use GFlowNets for Molecular Design?

GFlowNets are particularly well-suited for molecular design because:

1. The chemical space is vast and discrete
2. Molecules can be constructed sequentially (atom by atom, bond by bond)
3. Rewards are often only meaningful for complete structures
4. We want to discover diverse molecules with desired properties, not just a single "best" molecule

In our implementation, molecules are constructed sequentially by adding atoms and bonds, eventually creating a chemical graph structure that can be evaluated for properties of interest.

## Mathematical Framework

### Molecular State Space

A molecule can be represented as a graph $G = (V, E)$ where:
- $V$ is the set of atoms, each with properties like element type and position
- $E$ is the set of bonds, each with properties like bond type and connecting atoms

The state space consists of all valid molecular graphs that can be constructed sequentially, starting from an empty molecule. Each state $s$ in this space represents a partial or complete molecule.

### Action Space

The action space for molecular design includes:
- $\mathcal{A}_{\text{add\_atom}}$: Add an atom of a specific type at a specific position
- $\mathcal{A}_{\text{add\_bond}}$: Add a bond of a specific type between two existing atoms
- $\mathcal{A}_{\text{terminate}}$: Declare the molecule as complete

Each action $a \in \mathcal{A}$ transforms a state $s$ to a new state $s'$ according to the transition function $s' = T(s, a)$.

## Implementation Details

```julia
struct MoleculeData
    atoms::Vector{Symbol}  # Atom types (e.g., :C, :H, :O)
    bonds::Vector{Tuple{Int, Int, Int}}  # (atom1_idx, atom2_idx, bond_type)
end

struct MoleculeState <: GFlowNet.AbstractState
    data::MoleculeData
    complete::Bool  # Whether molecule construction is complete
end

struct AddAtomAction <: GFlowNet.AbstractAction
    atom_type::Symbol
    position::Tuple{Float64, Float64, Float64}
end

struct AddBondAction <: GFlowNet.AbstractAction
    atom1_idx::Int
    atom2_idx::Int
    bond_type::Int
end

struct TerminateMoleculeAction <: GFlowNet.AbstractAction end
```

### Reward Function Design

The reward function $R(s)$ for molecular design typically incorporates:
- Chemical validity: Ensuring the molecule follows chemical rules
- Desired properties: Such as drug-likeness, synthesizability, or binding affinity
- Novelty: Encouraging the discovery of previously unexplored structures

Mathematically, a reward function might take the form:

$$R(s) = w_1 \cdot \text{validity}(s) + w_2 \cdot \text{property}(s) + w_3 \cdot \text{novelty}(s)$$

where $w_i$ are weighting coefficients.

## Using the Molecular Design Example

To run the molecular design example:

```sh
julia examples/molecule_design/molecule_example.jl
```

The example will:
1. Define a molecular representation using a composition-based approach
2. Create action types for building molecules
3. Demonstrate the sequential construction of a simple molecule
4. Evaluate the constructed molecule for desired properties

## What the package's lattice domain is, and what is verified on it

`create_molecular_design_model` builds the domain above: the elements `[:C, :H, :O, :N]` by
default, at most 10 atoms and 15 bonds, one `AddAtomAction` per (element, lattice site) and
one `AddBondAction` per (atom pair, bond order). Two properties of its state representation
bound what a trained sampler can do, and are worth knowing before reading a result:

- `state_to_features` is a function of the atom-type counts, the bond count and the complete
  flag. The policy cannot tell apart two states whose counts coincide, so it can follow a
  reward-proportional law only up to that coarseness.
- `==` compares the atom and bond lists in the order they were written, so one molecule
  written in `k` orders is `k` states.

What is measured:

- `find_parent_for_action` recovers every parent of every reachable state, checked against a
  brute-force enumeration (`test/applications/test_molecular_design_parents.jl`). Before it
  existed no parent was known, `P_B` was 1 and the sampler followed `n(x) R(x)`, at TV 0.163
  to 0.168 from the reward law.
- `lattice_size` above 1 adds parallel edges and no states. The objectives read the
  probability of a transition, summed over the actions that share it, so the law does not
  depend on it (`test/theory/test_parallel_edges.jl`; the numbers are in
  [Policies](../api/policies.md#Backward-parents-and-parallel-edges)). At `lattice_size = 1`,
  two elements, at most four atoms and a reward on the counts, the exact law of a trained
  Trajectory Balance policy is 0.0009 from `R/Z`; at `lattice_size = 2`, under the same
  budget, 0.0006, where it was 0.3107.
- With atoms only every state has one parent, so `P_B` is 1 and whether it is learned makes
  no difference. With one bond allowed, `[C, O, C]` with bond `(1, 2)` has two parents, and
  `P_B` is a real distribution: on the three-atom instance with one bond (197 states, 24 with
  two parents) at `lattice_size = 2`, the exact law of a trained policy is 0.0034 from the
  uniform target under Trajectory Balance and 0.0019 with a learned `P_B` (600 iterations).
- `include_backward = true` builds a backward policy. `train_gflownet` refuses
  `DETAILED_BALANCE`, `SUB_TRAJECTORY_BALANCE` and
  `TRAJECTORY_LIKELIHOOD_MAXIMIZATION` on a model without one and `FLOW_MATCHING` on a model
  without `include_flow_estimator = true`; with them all of them train through this factory
  (`test/applications/test_molecular_design_parents.jl`).
- `SUB_TRAJECTORY_BALANCE` trains on this domain. `train_gflownet` used to return nothing but
  NaN here, at both `lattice_size = 1` and `2`: the loss differentiated the features, and
  Zygote refuses the comprehension they are built with.

## Applications

Molecular GFlowNets have potential applications in:

1. **Drug Discovery:** Generating candidate molecules with desired pharmacological properties
2. **Materials Science:** Designing molecules with specific physical or chemical characteristics
3. **Reaction Prediction:** Learning to generate likely products of chemical reactions
4. **Retrosynthesis Planning:** Suggesting plausible synthetic routes for target molecules

## Advantages Over Other Molecular Generation Methods

GFlowNets offer several advantages compared to other molecular generation approaches:

1. **SMILES-based methods (e.g., RNNs, Transformers):**
   - GFlowNets operate directly on molecular graphs rather than string representations
   - They explicitly model the construction process, potentially yielding more chemically valid structures

2. **Variational Autoencoders (VAEs):**
   - GFlowNets don't require finding a continuous latent space representation
   - They directly model the probability of each construction step

3. **Reinforcement Learning:**
   - GFlowNets aim to sample proportionally to rewards rather than maximizing a single reward
   - This promotes diversity in the generated molecules

## Further Reading

For a more detailed explanation of molecular design with GFlowNets, see the comprehensive documentation in the examples directory.

## Template-based reaction sessions

The server can construct a finite reaction domain using a locally installed
`data/reactions/reaction_templates.json` catalog and a `reaction_actions`
array in the training config. Each entry supplies `reaction_id`,
`reactant1_smiles`, and (for a bimolecular template) `reactant2_smiles`.
Template identifiers must fit the configured reaction feature channels.
A step after the first uses the preceding product as a reactant. A history
can terminate after its first valid product; `max_steps` caps its length.

The catalog is an external input. The default checkout reports its absence.
A path records template matches. Estimated yields, descriptor-based rewards
and generated coordinates are model outputs. Experimental synthesis, yields
or structures require independent measurements with provenance and units.
