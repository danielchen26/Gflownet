# GFlowNet.jl Examples

*Fully modernized examples showcasing production-ready GFlowNet implementations with cutting-edge 2024 research capabilities.*

## 🧩 **How the examples are built**

- `grid_world`, `active_learning`, `causal_discovery` and `molecule_design` build their
  model with the high-level interface: a `create_*` factory, then `TrainingConfig` and
  `train_gflownet()`.
- `grid_world`, `active_learning` and `causal_discovery` end by comparing the trained
  sampler with an exact law and exit with an error when it is off. Their READMEs record
  the numbers.
- `feature_acquisition/main.jl` trains no model. Its `GFlowNet (simulated)` results are
  computed from a formula.

## 📋 **Available Examples**

### **🔬 Core Features** *(Understanding GFlowNet Internals)*

#### **Objective Comparison**
```bash
cd examples/core_features/objective_comparison && julia objective_comparison.jl
```
**Features**:
- Side-by-side comparison of TRAJECTORY_BALANCE vs DETAILED_BALANCE
- Demonstrates backward policy learning and credit assignment
- Visualizes exploration patterns and convergence differences
- Comprehensive metrics and analysis

---

### **🎯 Grid World** *(Perfect for Beginners)*
```bash
cd examples/grid_world && julia --project=../.. grid_world.jl
```
**Configuration**: `TRAJECTORY_BALANCE` + `LEARNABLE_ESTIMATION`

**Features**:
- Clean introduction to GFlowNet concepts
- 5×5 grid navigation with multiple reward positions
- Checks the trained sampler against the exact law and fails when it is off
- Automatic path visualization and training progress plots
- Modern interface demonstration

**Why this configuration**: Right/Up moves make the state graph a DAG, and the target law is computable exactly (Z = 231.0; the best cell is drawn 21.65 % of the time)

See [grid_world/README.md](grid_world/README.md) for the reward table, the measured settings and the expected output.

---

### **🧪 Active Learning** *(Intermediate)*
```bash
cd examples/active_learning && julia active_learning.jl
```
**Configuration**: `TRAJECTORY_BALANCE` + `LEARNABLE_ESTIMATION`

**Features**:
- A batch of up to 5 experiments is selected one at a time from a pool of 50, each with a
  simulated value
- A batch is scored by the best experiment in it
- The exact law is known, and the run checks the sampler against it

**Why this configuration**: The selection is ordered, so every state has one parent and the
law a perfect sampler draws from has a closed form. The batch scores do not sum to 1, so
`Z` has to be learned. The example does not model information gain or cost.

See [active_learning/README.md](active_learning/README.md).

---

### **🔬 Feature Acquisition** *(benchmark only)*
```bash
julia --project=. examples/feature_acquisition/main.jl
```
**Trains no model.** The script runs three hand-written selection strategies on a
simulated problem and writes reports. Its `GFlowNet (simulated)` row comes from a formula,
and with its reward every run that spends the whole measurement budget scores 0. The README
says what would be needed to make it a GFlowNet example.

See [feature_acquisition/README.md](feature_acquisition/README.md).

---

### **📊 Causal Discovery** *(Research)*
```bash
cd examples/causal_discovery && julia causal_discovery.jl
```
**Configuration**: `TRAJECTORY_BALANCE` + `LEARNABLE_ESTIMATION`, with a replay buffer

**Features**:
- DAG structure learning from observational data, scored by the Gaussian BIC
- The exact posterior is computed by enumerating all 29,281 DAGs on five nodes
- The run checks the sampler against it and fails when it is off

**Why this configuration**: A graph can be built in many orders, and on-policy trajectory
balance alone collapses onto the complete graph; training with a replay buffer keeps the
sampler near the posterior. The graph rewards do not sum to 1, so `Z` has to be learned.

See [causal_discovery/README.md](causal_discovery/README.md).

---

### **⚛️ Molecular Design** *(Specialized)*
```bash
cd examples/molecule_design && julia molecule_example.jl
```
**Configuration**: `TRAJECTORY_BALANCE` + `LEARNABLE_ESTIMATION`

**Features**:
- Sequential molecule construction (atom-by-atom)
- Multi-scale molecular structure learning
- Hierarchical balance at different scales (bonds, rings, motifs, molecules)
- Chemical space optimization

**Why this configuration**: Molecular construction has natural hierarchical structure, chemical spaces are often enumerable

## 🔧 **Quick Setup**

### **One-Time Setup**
```bash
# Install all dependencies for all examples
julia examples/setup_examples.jl
```

### **Run Any Example**
```bash
# Choose your experience level
cd examples/grid_world && julia --project=../.. grid_world.jl  # Beginner
cd examples/active_learning && julia active_learning.jl # Intermediate
cd examples/causal_discovery && julia causal_discovery.jl # Research
cd examples/molecule_design && julia molecule_example.jl  # Specialized
julia --project=. examples/feature_acquisition/main.jl    # Benchmark only, trains no model
```

## 📊 **Configuration Comparison**

| **Example** | **Objective** | **Z Method** | **Complexity** | **Key Feature** |
|-------------|---------------|--------------|----------------|-----------------|
| Grid World | `TRAJECTORY_BALANCE` | `LEARNABLE_ESTIMATION` | Beginner | Checked against the exact law |
| Active Learning | `TRAJECTORY_BALANCE` | `LEARNABLE_ESTIMATION` | Intermediate | Checked against the exact law |
| Feature Acquisition | none: no model is trained | | | Simulated results |
| Causal Discovery | `TRAJECTORY_BALANCE` | `LEARNABLE_ESTIMATION` | Research | Checked against the exact posterior |
| Molecular Design | `TRAJECTORY_BALANCE` | `LEARNABLE_ESTIMATION` | Specialized | Molecule construction |

These are the configurations the example scripts pass today, not recommendations.
`SIMPLE_ESTIMATION` fixes Z at 1, which only suits rewards that sum to 1.

## 🎓 **Learning Progression**

### **1. Start Here: Grid World**
- Understand basic GFlowNet concepts
- Learn state/action definitions
- See flow conservation in action
- Modern training interface introduction

### **2. Intermediate: Active Learning**
- Building a batch one decision at a time
- An ordered selection: every state has exactly one parent
- Checking a sampler against a closed-form law

### **3. Advanced: Feature Acquisition**
- A benchmark of hand-written selection strategies; no GFlowNet is trained

### **4. Research: Causal Discovery**
- Sampling a posterior over graphs
- Comparing the sampler with the exact posterior, enumerated
- On-policy training collapsing without a replay buffer

### **5. Specialized: Molecular Design**
- Domain-specific optimization
- Hierarchical structures
- Scale-aware learning
- Chemical space expertise

## 🛠️ **What You'll See**

The end of `active_learning.jl`, verbatim except for elided lines. The three checked
examples print their comparison with the exact law and then this line:

```
Checking the trained sampler against the exact law
------------------------------------------------------------
   ✓ [active learning model] all 2000 iterations produced a finite loss
   ✓ [partition function Z = sum of batch rewards] 2.040140490061e8 vs target 2.094988215565e8 — relative error 2.62% <= 5.0%
   ✓ [batches containing the best experiment] share 0.1207 within ±0.01 of the exact probability 0.1235 (binomial standard error 0.0033 at n = 10000)
   ✓ [mean reward of a drawn batch] mean 0.8273 within ±0.01 of the exact value 0.8295

Statistic                                 Sampled       Exact   Uniform draw
P(batch contains the best experiment)        0.1207      0.12351       0.0996
Mean reward of a batch                      0.8273      0.82951       0.8061
P(batch has 5 experiments)                  0.9997      0.97910       0.9783
...
All convergence assertions passed.
```

When a check fails the script exits with an error that names the statistic and both
values, for example after a run with a single training iteration:

```
ERROR: LoadError: CONVERGENCE ASSERTION FAILED [partition function Z = sum of batch rewards]: observed 3.142897602809009, expected 2.0949882155648017e8, relative error 100.0%, required <= 5.0%.
```

## 📈 **Modern vs Legacy**

### **❌ OLD (What we had)**
```julia
# Manual training loops in every example
for iter in 1:n_iterations
    trajectories = [sample_trajectory(model) for _ in 1:batch_size]
    loss, grad = compute_loss_and_grad(model, trajectories)
    apply_optimizer!(model, grad)
    # ... manual logging, Z estimation, error handling
end
```

### **✅ NEW (What we have now)**
```julia
# Clean, consistent, optimized training
config = TrainingConfig(
    objective=TRAJECTORY_BALANCE,
    partition_function_method=LEARNABLE_ESTIMATION,
    batch_size=32,
    n_iterations=1000
)

history = train_gflownet(model, config; verbose=true)
```

## 🎯 **Preset Configurations**

Three exported presets return a `TrainingConfig`; each example also states its own
configuration with the values it was measured at:

```julia
config = create_default_config()                    # 1000 iterations, batch 32, learning rate 1e-3
config = create_default_config(DETAILED_BALANCE)    # same, with the objective's own adjustments
config = create_fast_config()                       # 100 iterations, batch 16, learning rate 1e-2
config = create_robust_config()                     # 2000 iterations, batch 64, learning rate 5e-4
```

There is no per-domain configuration helper.

## 📁 **Example Structure**

Each example directory has:
- `Project.toml` - Its own environment, resolving GFlowNet through a `[sources]` entry
- `Manifest.toml` - Not tracked; resolved on the first run
- `[example].jl` - The script
- `README.md` - What it does and what it checks
- Output files of the last run; where they go is stated in each README

## 🔄 **Migration from Legacy**

If you have old GFlowNet code, the **modernization is straightforward**:

1. **Replace training loops** with `TrainingConfig` + `train_gflownet()`
2. **Select appropriate objective** for your domain type
3. **Choose Z estimation method** based on space characteristics
4. **Call `assert_finite_iterations`** after training (`examples/convergence_assertions.jl`):
   `train_gflownet` records NaN for an iteration that raised and keeps going
5. **Use training history** for metrics and visualization

See the [Migration Guide](../docs/src/manual/migration.md) for detailed instructions.

## ✅ **What is checked**

- `grid_world`, `active_learning` and `causal_discovery` compare the trained sampler with
  an exact law and exit with an error when it falls outside the bands recorded in their
  READMEs.
- Seventeen scripts fail when any training iteration raised, through
  `assert_finite_iterations` from `examples/convergence_assertions.jl`.
- Ten scripts call `train_gflownet` without that check. Eight are current examples:
  `comprehensive_training_example.jl`, `core_features/direct_flow/direct_flow_demo.jl`,
  `core_features/flow_matching/flow_matching_demo.jl`,
  `core_features/multi_start/multi_start_demo.jl`,
  `core_features/objective_comparison/simple_comparison.jl`,
  `core_features/tlm_quick_test.jl`, `grid_world/report_generation.jl` and
  `molecule_design/molecule_example.jl`. The other two are earlier implementations kept
  under `feature_acquisition/archive/`.
- `feature_acquisition/main.jl` has nothing to check: it trains no model.

All of this was measured on one machine (Apple M4 Max) with Julia 1.12.4.

## 📚 **Next Steps**

After exploring the examples:
- Read the [Core Concepts](../docs/src/guide/core_concepts.md) for theoretical background
- Study [Training Objectives](../docs/src/guide/training_objectives.md) for advanced techniques
- Check [API Reference](../docs/src/api/) for implementation details
- Contribute new examples using the modern patterns!

---

*These examples showcase the full power of modern GFlowNet.jl while maintaining clarity and educational value.* 🎯 