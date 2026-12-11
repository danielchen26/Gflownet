# GFlowNet.jl

*Production-ready Generative Flow Networks implementation in Julia with comprehensive architecture and professional tooling*

[![Version](https://img.shields.io/badge/Version-1.0.0-brightgreen.svg)](CHANGELOG.md)
[![Julia](https://img.shields.io/badge/Julia-1.9+-blue.svg)](https://julialang.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22117533.svg)](https://doi.org/10.5281/zenodo.22117533)
[![Status](https://img.shields.io/badge/Status-Production_Ready-success.svg)](#production-ready-features)

> **🎉 NEW: Version 1.0.0 Release!** Complete transformation to production-grade package with revolutionary visualizations, comprehensive data export, and publication-ready output.

## What are Generative Flow Networks (GFlowNets)?

**GFlowNets** are a breakthrough class of generative models that learn to sample diverse, high-quality objects **proportionally to a reward function**. Unlike traditional methods that find single optimal solutions, GFlowNets discover and sample from the entire distribution of high-reward candidates.

### Mathematical Foundation

GFlowNets model the generative process as a **flow network** where:
- **States** represent partial objects (e.g., partially built molecules)
- **Actions** extend objects (e.g., add atoms)
- **Edge flows** are nonnegative mass; dividing by the total outgoing flow gives transition probabilities
- **Terminal rewards** define the target distribution

The key insight: **flow conservation** ensures that the probability of generating an object equals its normalized reward:

```
P(X = x) = R(x) / Z,     Z = sum of rewards over reachable terminal states
```

### Why GFlowNets?

| Method | Diverse Solutions | Proportional Sampling | Amortized Learning | Global Exploration |
|--------|------------------|----------------------|-------------------|-------------------|
| **Gradient Descent** | ❌ | ❌ | ❌ | ❌ |
| **MCMC** | ✅ | ⚠️ | ❌ | ⚠️ |
| **Evolutionary** | ⚠️ | ❌ | ❌ | ⚠️ |
| **GFlowNets** | ✅ | ✅ | ✅ | ✅ |

## 🏗️ Package Architecture

GFlowNet.jl follows modern ML package design with clean separation of concerns and comprehensive tooling:

```
src/
├── core/                          # 🔵 Core Abstractions & Algorithms
│   ├── types.jl                  # Fundamental types and structures
│   ├── graphs.jl                 # DAG operations and analysis
│   ├── policies.jl               # Policy functions (P_F, P_B, Z)
│   ├── flows.jl                  # Flow conservation and computation
│   ├── balance.jl                # Balance conditions (TB, DB, FM)
│   ├── sampling.jl               # Trajectory sampling algorithms
│   ├── objectives.jl             # Training objectives and loss functions
│   └── interface.jl              # High-level interface functions
├── training/                      # 🟠 Training Infrastructure
│   └── configuration.jl          # Training configs and hyperparameters
├── utils/                         # 🟡 Utilities & Professional Tooling
│   ├── validation.jl             # Input validation and error handling
│   ├── logging.jl                # Training progress monitoring
│   ├── visualization.jl          # Professional plotting system
│   ├── report.jl                 # Automated report generation
│   └── utils.jl                  # General utility functions
├── applications/                  # 🟢 Domain Implementations
│   ├── grid_world.jl             # Grid navigation (flagship example)
│   ├── molecular_design.jl       # Atom-level chemical synthesis (legacy)
│   ├── molecular_generation.jl   # Fragment-based generation (BRICS, MOGFN)
│   ├── causal_discovery.jl       # DAG structure learning
│   └── active_learning.jl        # Experiment selection
└── extensions/                    # 🟣 Advanced Features
    ├── continuous.jl             # Continuous state spaces
    ├── non_acyclic.jl            # Non-DAG structures
    └── information.jl            # Information-theoretic objectives
```

### 🧠 Architecture Overview

#### Simple Visual Hierarchy
```
                    🎯 GFlowNet.jl v1.0.0
                    Production-Ready Package
                           │
        ┌──────────────────┼──────────────────┐
        │                  │                  │
    🔵 CORE             🟠 TRAINING      🟡 PROFESSIONAL
   MATHEMATICAL           SYSTEM           TOOLING
   FOUNDATION               │                │
        │                   │                │
   • types.jl          • configuration.jl   • visualization.jl
   • graphs.jl         • TrainingConfig     • report.jl  
   • policies.jl       • Validation         • logging.jl
   • flows.jl          • Optimization       • utils.jl
   • sampling.jl
   • interface.jl
        │
        └─────────────┬─────────────┐
                      │             │
                🟢 APPLICATIONS  🟣 EXTENSIONS
                     │             │
                • grid_world.jl   • continuous.jl
                • molecular.jl    • non_acyclic.jl
                • causal.jl       • information.jl
                • active_learn.jl
                • features.jl
```

### 🧠 Detailed Architecture Overview

#### Main Package Structure
```mermaid
graph TB
    subgraph "🎯 GFlowNet.jl - Production Ready Package"
        A["🔵 CORE ENGINE<br/><br/>Mathematical Foundation<br/>• Types & Graphs<br/>• Policies & Flows<br/>• Sampling & Objectives"]
        B["🟠 TRAINING<br/><br/>Configuration System<br/>• TrainingConfig<br/>• Validation<br/>• Optimization"]
        C["🟡 PROFESSIONAL TOOLS<br/><br/>Visualization & Export<br/>• Publication Plots<br/>• HTML Reports<br/>• CSV Data Export"]
        D["🟢 APPLICATIONS<br/><br/>Domain Examples<br/>• Grid World (flagship)<br/>• Molecular Design<br/>• Causal Discovery"]
        E["🟣 EXTENSIONS<br/><br/>Advanced Features<br/>• Continuous Spaces<br/>• Non-Acyclic Graphs<br/>• Information Theory"]
    end
    
    A --> B
    A --> C
    A --> D
    B --> D
    C --> D
    A --> E
    
    classDef coreStyle fill:#e3f2fd,stroke:#1976d2,stroke-width:4px,color:#000,font-size:14px
    classDef trainStyle fill:#fff3e0,stroke:#f57c00,stroke-width:4px,color:#000,font-size:14px
    classDef utilStyle fill:#fff9c4,stroke:#f9a825,stroke-width:4px,color:#000,font-size:14px
    classDef appStyle fill:#e8f5e8,stroke:#388e3c,stroke-width:4px,color:#000,font-size:14px
    classDef extStyle fill:#f3e5f5,stroke:#7b1fa2,stroke-width:4px,color:#000,font-size:14px
    
    class A coreStyle
    class B trainStyle
    class C utilStyle
    class D appStyle
    class E extStyle
```

#### Core Mathematical Engine
```mermaid
graph LR
    subgraph "🔵 Core Mathematical Foundation"
        A1["types.jl<br/>States & Models"]
        A2["graphs.jl<br/>DAG Operations"]
        A3["policies.jl<br/>P_F, P_B, Z"]
        A4["flows.jl<br/>Conservation"]
        A5["sampling.jl<br/>Trajectories"]
        A6["interface.jl<br/>High-Level API"]
    end
    
    A1 --> A2
    A2 --> A3
    A3 --> A4
    A4 --> A5
    A5 --> A6
    
    classDef coreFile fill:#e3f2fd,stroke:#1976d2,stroke-width:3px,font-size:12px
    class A1,A2,A3,A4,A5,A6 coreFile
```

### 🔗 Component Relationships

```
Core Engine (Mathematical Foundation)
├── types.jl → Used by all modules (base abstractions)
├── graphs.jl → Used by sampling.jl, interface.jl
├── policies.jl → Used by flows.jl, balance.jl
├── flows.jl → Used by objectives.jl, balance.jl
├── balance.jl → Used by objectives.jl, training/
├── sampling.jl → Used by interface.jl, applications/
├── objectives.jl → Used by training/, interface.jl
└── interface.jl → Main user API, integrates all components

Training System
└── configuration.jl → Used by interface.jl, applications/

Professional Tooling
├── validation.jl → Used throughout for safety
├── logging.jl → Used by training system
├── visualization.jl → Used by applications/ for plots
├── report.jl → Used by applications/ for export
└── utils.jl → General utilities used everywhere

Applications (Domain-Specific)
├── grid_world.jl → Flagship example, uses core + utils
├── molecular_design.jl → Atom-level chemistry (legacy)
├── molecular_generation.jl → Fragment-based chemistry (BRICS, MOGFN, oracles)
├── causal_discovery.jl → Statistical learning
└── active_learning.jl → Experiment design

Extensions (Advanced Features)
├── continuous.jl → Extends core for continuous spaces
├── non_acyclic.jl → Extends graphs.jl for cycles
└── information.jl → Extends objectives.jl with info theory
```

## 🎯 Core Components Deep Dive

### 1. Mathematical Engine (`core/`)
- **Types System**: Robust abstractions for states, actions, policies, and models
- **Graph Theory**: DAG construction, analysis, and manipulation
- **Policy Functions**: Forward policy P_F, backward policy P_B, flow estimator Z
- **Flow Mathematics**: Flow conservation, recursive computation, caching
- **Balance Conditions**: Trajectory Balance, Detailed Balance, Flow Matching
- **Sampling Algorithms**: Trajectory generation with configurable strategies
- **Objective Functions**: Loss computation for various training objectives
- **High-Level Interface**: Clean API that hides complexity

### 2. Training Infrastructure (`training/`)
- **Configuration System**: Comprehensive training configuration with validation
- **Hyperparameter Management**: Learning rate, batch size, objective selection
- **Training Objectives**: TRAJECTORY_BALANCE, DETAILED_BALANCE, FLOW_MATCHING
- **Partition Function Methods**: `LEARNABLE_ESTIMATION` (Z is learned), `SIMPLE_ESTIMATION` (Z fixed at 1)
- **Optimization Methods**: ADAM, RMSPROP, SGD, ADAMW

### 3. Professional Tooling (`utils/`)
- **Validation Framework**: Comprehensive input validation and error handling
- **Logging System**: Training progress monitoring and metrics collection
- **Visualization Engine**: Publication-quality plots with professional aesthetics
- **Report Generation**: Automated HTML reports and CSV data export
- **Utility Functions**: Performance monitoring, caching, and helper functions

### 4. Domain Applications (`applications/`)
Each application demonstrates GFlowNet usage in specific domains:

| Application | Domain | Key Features | Complexity |
|-------------|--------|--------------|------------|
| **Grid World** | Navigation | Sampler checked against the exact law | Beginner |
| **Molecular Design** | Chemistry | Constraint handling, validity checking | Advanced |
| **Causal Discovery** | Statistics | DAG structure learning, interventions | Research |
| **Active Learning** | ML | Experiment selection, information gain | Intermediate |
| **Feature Acquisition** | Data Science | Budget constraints, multi-objective | Advanced |

## 🎨 Professional Features (v1.0.0)

### Revolutionary Visualization System
- **Dark Theme Aesthetics**: Professional plots suitable for publications
- **High-Resolution Output**: 300+ DPI for research papers
- **Intelligent Design**: Legends positioned to never obstruct critical information
- **Comprehensive Analysis**: Training progress, reward distributions, trajectory paths
- **Interactive Elements**: Hover effects and responsive design in HTML reports

### Comprehensive Data Export
- **CSV Suite**: Complete trajectory data, rewards, training metrics, position statistics
- **HTML Reports**: Professional analysis reports with embedded visualizations
- **Raw Data Access**: All data exported for custom analysis and reproducibility
- **Structured Analysis**: Mathematical validation and performance summaries

### Production Architecture
- **Zero Warnings**: Clean module precompilation without method conflicts
- **Type Optimized**: Consistent Float32 usage for maximum performance
- **Error Handling**: Comprehensive validation and graceful error recovery
- **Path Management**: Organized directory structure and file handling

## 🚀 Quick Start

### Installation

Requires **Julia 1.11 or newer** (`Project.toml` `[compat] julia = "1.11"`).

```julia
using Pkg
Pkg.develop(url = "https://github.com/danielchen26/Gflownet.git")
Pkg.instantiate()
```

`Pkg.instantiate()` is required, not optional: `Manifest.toml` is untracked by
policy, so dependencies are resolved on your machine.

The molecular-design pipeline needs RDKit, which arrives through `PythonCall` +
`CondaPkg`. Instantiating builds that conda environment automatically from
`CondaPkg.toml` (Python, RDKit, NumPy, scikit-learn, umap-learn — roughly 1 GB,
one time). Verify it:

```julia
using PythonCall
pyimport("rdkit").__version__     # e.g. "2026.03.5"
```

### Quick Start: Proportional Sampling on a Grid

About three minutes on a laptop, 2000 training iterations being about 160 s of that.

```julia
using GFlowNet

# 5×5 grid with Right / Up / Terminate moves. Z is learnable by default.
model = create_grid_world_gflownet(
    grid_size=5,
    reward_positions=Dict(
        (5, 5) => 50.0, (1, 5) => 40.0, (5, 1) => 40.0,
        (3, 3) => 30.0, (2, 4) => 20.0, (4, 2) => 20.0
    ),
    learning_rate=0.003
)

config = TrainingConfig(
    objective=TRAJECTORY_BALANCE,
    partition_function_method=LEARNABLE_ESTIMATION,
    n_iterations=2000, batch_size=32, learning_rate=0.003,
    use_replay_buffer=true
)
history = train_gflownet(model, config; verbose=false)

# Draw from the trained policy. A GFlowNet samples terminal states in proportion
# to their reward, so the best cell comes up 50/231 = 21.65% of the time, not always.
trajectories = [sample_trajectory(model) for _ in 1:3000]
rewards = [reward(traj.states[end]) for traj in trajectories]

exp(model.parameters.log_Z)                  # the total reward, 231.0
count(>=(50.0), rewards) / length(rewards)   # the best cell's share, 0.2165
```

**Result**: the two last lines come out close to `231.0` and `0.2165` (measured over 12
seeds: Z within 0.3 %, best-cell share 0.208-0.234). The
[grid world example](examples/grid_world/README.md) runs the same model with assertions,
four figures, an HTML report and CSV export.

## 📚 Complete Application Suite

### 🎯 Grid World (Flagship Example)
```bash
cd examples/grid_world
julia --project=../.. grid_world.jl
```

**Demonstrates**: Core concepts, proportional sampling checked against the exact law, reporting

**Generated Output** (in `examples/grid_world/results/`):
- `comprehensive_report_*.html` (12KB) - Analysis with the exact law
- `grid_trajectories_*.png` (350KB) - Grid, reward cells, visit counts, drawn paths
- `reward_distribution_*.png` (270KB) - Reward histogram
- `training_progress_*.png` (290KB) - Training dynamics
- `position_heatmap_*.png` (120KB) - Visit count per cell
- `trajectories_*.csv` (740KB) - Complete step-by-step data
- `rewards_*.csv` (70KB) - Reward per trajectory

### 🧪 Active Learning
```bash
cd examples/active_learning
julia --project=../.. active_learning.jl
```

**Demonstrates**: Sequential decision making, experiment selection, information gain

### 🔬 Feature Acquisition  
```bash
cd examples/feature_acquisition
julia --project=../.. main.jl
```

**Demonstrates**: Budget constraints, multi-objective optimization, comprehensive benchmarking

### 📊 Causal Discovery
```bash
cd examples/causal_discovery
julia --project=../.. causal_discovery.jl
```

**Demonstrates**: DAG structure learning, statistical evaluation, research applications

### ⚛️ Molecular Design
```bash
cd examples/molecule_design
julia --project=../.. molecule_example.jl
```

**Demonstrates**: Constraint handling, domain expertise, chemical validity

## 🧪 Molecular Design Pipeline

Fragment-based molecular generation, merged from the `core-development` branch.
None of this is reachable through the atom-level `molecular_design.jl` legacy
path — it lives in its own load graph, entered by the visualization server.

| Capability | Implementation |
|---|---|
| Fragment-based generation (BRICS) | `src/applications/molecular_generation.jl` |
| Reaction-constrained generation | `src/utils/visualization/domains/reaction_molecular.jl` |
| RDKit bridge (fingerprints, scaffolds, properties, docking) | `src/utils/visualization/python/rdkit_bridge.jl` |
| TDC oracles + budget tracking | `src/utils/visualization/python/oracle_bridge.jl`, `core/oracle_manager.jl` |
| PMO 23-task benchmark | `src/utils/visualization/core/pmo_benchmark.jl` |
| SQLite persistence for generated molecules | `src/utils/visualization/core/database.jl` |
| Multi-objective (MOGFN) and Pareto fronts | `molecular_generation.jl`, `pmo_benchmark.jl` |

Python dependencies are declared in `CondaPkg.toml` and built automatically by
`Pkg.instantiate()`. Do **not** add a `[pip.deps]` section: mixing pip and conda
dependencies makes pixi fetch a conda→PyPI mapping over the network, and that
failure is fatal to `using PythonCall`, which takes the whole server down.

Chemistry-dependent tests are opt-in so that `Pkg.test()` needs no Python:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'                      # pure Julia
GFLOWNET_TEST_RDKIT=true julia --project=. -e 'using Pkg; Pkg.test()'
GFLOWNET_TEST_TDC=true   julia --project=. -e 'using Pkg; Pkg.test()'  # network
```

Benchmark results: [`reports/2026-03-01_molecular_generation_benchmark_report.md`](reports/2026-03-01_molecular_generation_benchmark_report.md).

## 📈 Performance & Validation

### Grid World Results

The flagship example, seed 42: 2000 training iterations, then 3000 draws from the
trained policy.

```
Training:         2000/2000 iterations produced a finite loss
Learned Z:        230.1   (exact 231.0, 0.4% low)
Best-cell share:  20.1%   (exact 21.65%)
Mean reward:      31.5    (exact 32.3)
Terminal cells:   24 of 24 reached
TV from exact:    0.045   (a perfect sampler shows 0.026 at 3000 draws)

Over 12 seeds at this configuration:
Learned Z within 0.3% of 231.0, best-cell share 0.208-0.234
```

The example exits non-zero when any of its three assertions fails: every iteration
finite, learned Z within 5 % of 231.0, best-cell share within ±0.05 of 0.2165.

### Output Quality
- **Visualizations**: 300+ DPI publication-ready plots
- **Data Export**: Complete CSV files with all metrics
- **Reports**: Professional HTML with responsive design
- **Analysis**: Mathematical validation and performance summaries

## 🎓 Educational & Research Value

### For Researchers
- **Publication Ready**: High-quality figures and comprehensive analysis
- **Reproducible**: Complete data export and deterministic results
- **Extensible**: Clean architecture for new domains and objectives
- **Validated**: Mathematical correctness verified

### For Educators  
- **Clean Examples**: Professional code demonstrating best practices
- **Comprehensive**: Complete workflow from theory to results
- **Visual**: Beautiful plots for lectures and presentations
- **Progressive**: Examples from beginner to research level

### For Industry
- **Production Ready**: Robust error handling and validation
- **Scalable**: Type-optimized performance for large problems
- **Professional**: Corporate-quality reporting and visualization
- **Maintainable**: Clean architecture and comprehensive documentation

## 🤝 Contributing

See **[CONTRIBUTING.md](CONTRIBUTING.md)** for the setup, test, server, frontend
and docs commands, plus the rules that keep the suite honest (registering new
test files, the `GFLOWNET_TEST_RDKIT` gate, and why `CondaPkg.toml` must not
gain a `[pip.deps]` section).

Release history is in **[CHANGELOG.md](CHANGELOG.md)**.

Quick start for contributors:

```bash
git clone https://github.com/danielchen26/Gflownet.git
cd Gflownet
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'using Pkg; Pkg.test()'
```

## 📄 License & Citation

**License**: MIT License, Copyright (c) 2025–2026 Tianchi Chen - see [LICENSE](LICENSE) for details.

Under the MIT License, any copy, modification, or redistribution of this code
(or substantial portions of it) must retain the copyright notice and the full
license text.

**Citation**: If you use GFlowNet.jl in academic work, please cite:

> Tianchi Chen. *GFlowNet.jl: A Julia Framework for Generative Flow Networks*.
> Version 1.0.0, 2026. https://doi.org/10.5281/zenodo.22117533

BibTeX:
```bibtex
@software{chen_gflownet_jl_2026,
  author    = {Chen, Tianchi},
  title     = {GFlowNet.jl: A Julia Framework for Generative Flow Networks},
  version   = {1.0.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.22117533},
  url       = {https://doi.org/10.5281/zenodo.22117533},
  license   = {MIT}
}
```

**DOI**: [`10.5281/zenodo.22117533`](https://doi.org/10.5281/zenodo.22117533)
always resolves to the latest release. To cite this exact version, use the
v1.0.0 DOI [`10.5281/zenodo.22117534`](https://doi.org/10.5281/zenodo.22117534).

Machine-readable citation metadata lives in [CITATION.cff](CITATION.cff);
GitHub renders a "Cite this repository" button from it.

## 🌟 Transformation Showcase

### Before v1.0.0
- ❌ Research prototype with basic functionality
- ❌ Cluttered visualizations and inconsistent output
- ❌ Manual implementations and method conflicts
- ❌ Limited data export and analysis capabilities

### After v1.0.0
- ✅ Production-grade package with comprehensive architecture
- ✅ Professional visualizations and publication-ready output
- ✅ High-level interface with automated workflows
- ✅ Complete data export and professional reporting

---

**🎯 GFlowNet.jl v1.0.0 - Where Mathematical Rigor Meets Production Excellence**

*A comprehensive implementation combining theoretical foundations with professional tooling for real-world applications.*

**Ready to explore?** Start with: `cd examples/grid_world && julia --project=../.. grid_world.jl`
