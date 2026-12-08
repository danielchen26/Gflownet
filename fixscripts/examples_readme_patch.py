# examples_readme_patch.py -- factual corrections to examples/README.md, checked one by one
# against the scripts (see the fix evidence for each).
import pathlib, sys
p = pathlib.Path(sys.argv[1])
s = p.read_text()

def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:80])
    s = s.replace(old, new)

rep('''## 🚀 **Modern Features in All Examples**

Every example now uses:
- **Modern Training Interface**: `TrainingConfig` + `train_gflownet()` 
- **Advanced Objectives**: Domain-optimized training objectives
- **Intelligent Z Estimation**: Automatic partition function learning
- **Robust Error Handling**: Graceful fallbacks and comprehensive monitoring
- **Rich Visualization**: Training progress and results automatically generated
''', '''## 🧩 **How the examples are built**

- `grid_world`, `active_learning`, `causal_discovery` and `molecule_design` build their
  model with the high-level interface: a `create_*` factory, then `TrainingConfig` and
  `train_gflownet()`.
- `grid_world`, `active_learning` and `causal_discovery` end by comparing the trained
  sampler with an exact law and exit with an error when it is off. Their READMEs record
  the numbers.
- `feature_acquisition/main.jl` trains no model. Its `GFlowNet (simulated)` results are
  computed from a formula.
''')

rep('''**Features**:
- Intelligent experiment selection strategy
- Sequential decision making with credit assignment
- Dynamic experiment value handling
- Robust training with fallback mechanisms

**Why this configuration**: Sequential decisions benefit from sub-trajectory balance, dynamic values need adaptive Z estimation

---''', '''**Features**:
- A batch of up to 5 experiments is selected one at a time from a pool of 50, each with a
  simulated value
- A batch is scored by the best experiment in it
- The exact law is known, and the run checks the sampler against it

**Why this configuration**: The selection is ordered, so every state has one parent and the
law a perfect sampler draws from has a closed form. The batch scores do not sum to 1, so
`Z` has to be learned. The example does not model information gain or cost.

See [active_learning/README.md](active_learning/README.md).

---''')

rep('''### **🔬 Feature Acquisition** *(Most Advanced)*
```bash
cd examples/feature_acquisition && julia main.jl
```
**Configuration**: `SUB_TRAJECTORY_BALANCE` + `LEARNABLE_ESTIMATION`

**Features**:
- Strategic experimental design with budget constraints
- Non-deterministic path handling (multiple ways to reach same feature sets)
- Sparse important decision focusing with difficulty targeting
- Real-world drug discovery application scenarios

**Why this configuration**: Most complex example needing cutting-edge techniques for non-deterministic environments with sparse critical decisions

---''', '''### **🔬 Feature Acquisition** *(benchmark only)*
```bash
julia --project=. examples/feature_acquisition/main.jl
```
**Trains no model.** The script runs three hand-written selection strategies on a
simulated problem and writes reports. Its `GFlowNet (simulated)` row comes from a formula,
and with its reward every run that spends the whole measurement budget scores 0. The README
says what would be needed to make it a GFlowNet example.

See [feature_acquisition/README.md](feature_acquisition/README.md).

---''')

rep('''**Features**:
- DAG structure learning from observational data
- Complete theoretical formulation with P_B term
- Complex graph space navigation
- BIC scoring and structural Hamming distance evaluation

**Why this configuration**: Non-deterministic graph construction requires general TB, complex spaces need sampling-based Z estimation

---''', '''**Configuration**: `TRAJECTORY_BALANCE` + `LEARNABLE_ESTIMATION`, with a replay buffer

**Features**:
- DAG structure learning from observational data, scored by the Gaussian BIC
- The exact posterior is computed by enumerating all 29,281 DAGs on five nodes
- The run checks the sampler against it and fails when it is off

**Why this configuration**: A graph can be built in many orders, and on-policy trajectory
balance alone collapses onto the complete graph; training with a replay buffer keeps the
sampler near the posterior. The graph rewards do not sum to 1, so `Z` has to be learned.

See [causal_discovery/README.md](causal_discovery/README.md).

---''')

rep('''cd examples/grid_world && julia --project=../.. grid_world.jl  # Beginner
cd examples/active_learning && julia active_learning.jl # Intermediate  
cd examples/feature_acquisition && julia main.jl        # Advanced
cd examples/causal_discovery && julia causal_discovery.jl # Research
cd examples/molecule_design && julia molecule_example.jl  # Specialized''', '''cd examples/grid_world && julia --project=../.. grid_world.jl  # Beginner
cd examples/active_learning && julia active_learning.jl # Intermediate
cd examples/causal_discovery && julia causal_discovery.jl # Research
cd examples/molecule_design && julia molecule_example.jl  # Specialized
julia --project=. examples/feature_acquisition/main.jl    # Benchmark only, trains no model''')

rep('''| Active Learning | `TRAJECTORY_BALANCE` | `SIMPLE_ESTIMATION` | Intermediate | Sequential decisions |
| Feature Acquisition | `SUB_TRAJECTORY_BALANCE` | `LEARNABLE_ESTIMATION` | Advanced | Budget-constrained selection |
| Causal Discovery | `TRAJECTORY_BALANCE` | `LEARNABLE_ESTIMATION` | Research | DAG structure learning |''', '''| Active Learning | `TRAJECTORY_BALANCE` | `LEARNABLE_ESTIMATION` | Intermediate | Checked against the exact law |
| Feature Acquisition | none: no model is trained | | | Simulated results |
| Causal Discovery | `TRAJECTORY_BALANCE` | `LEARNABLE_ESTIMATION` | Research | Checked against the exact posterior |''')

rep('''### **2. Intermediate: Active Learning**
- Sequential decision making
- Credit assignment importance
- Dynamic environments
- Sub-trajectory balance benefits

### **3. Advanced: Feature Acquisition**
- Non-deterministic path handling
- Sparse decision importance
- Real-world complexity
- Cutting-edge techniques

### **4. Research: Causal Discovery**
- Complete theoretical formulation
- Complex space navigation
- Advanced evaluation metrics
- Production research code''', '''### **2. Intermediate: Active Learning**
- Building a batch one decision at a time
- An ordered selection: every state has exactly one parent
- Checking a sampler against a closed-form law

### **3. Advanced: Feature Acquisition**
- A benchmark of hand-written selection strategies; no GFlowNet is trained

### **4. Research: Causal Discovery**
- Sampling a posterior over graphs
- Comparing the sampler with the exact posterior, enumerated
- On-policy training collapsing without a replay buffer''')

rep('''Each example is **self-contained** with:
- `Project.toml` - Isolated dependencies
- `Manifest.toml` - Exact versions
- `[example].jl` - Main executable
- `README.md` - Specific documentation
- Generated outputs (`.png`, `.csv` files)''', '''Each example directory has:
- `Project.toml` - Its own environment, resolving GFlowNet through a `[sources]` entry
- `Manifest.toml` - Not tracked; resolved on the first run
- `[example].jl` - The script
- `README.md` - What it does and what it checks
- Output files of the last run; where they go is stated in each README''')

rep('''3. **Choose Z estimation method** based on space characteristics
4. **Add error handling** with try-catch blocks
5. **Use training history** for metrics and visualization''', '''3. **Choose Z estimation method** based on space characteristics
4. **Call `assert_finite_iterations`** after training (`examples/convergence_assertions.jl`):
   `train_gflownet` records NaN for an iteration that raised and keeps going
5. **Use training history** for metrics and visualization''')

p.write_text(s)
print("ok")
