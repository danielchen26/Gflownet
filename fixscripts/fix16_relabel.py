# fix16_relabel.py -- make examples/feature_acquisition/main.jl say what it does: no
# GFlowNet is trained; the "GFlowNet" row of its reports is computed from a formula.
import pathlib, sys
p = pathlib.Path(sys.argv[1])
s = p.read_text()

def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:90])
    s = s.replace(old, new)

# ---- the baseline results carry the key the reports read ----
rep('''        :mean_measurements => mean(measurements_used),
        :std_measurements => std(measurements_used),''', '''        :mean_measurements => mean(measurements_used),
        :avg_measurements => mean(measurements_used),   # the key the comparison table reads
        :std_measurements => std(measurements_used),''')

# ---- plot of the simulated curve ----
rep('''        title!(p3, "GFlowNet Training Progress")''', '''        title!(p3, "Simulated Curve (No Model Was Trained)")''')
rep('''        println("   • Saved GFlowNet training progress: $(gfn_training_file)")''', '''        println("   • Saved the simulated GFlowNet curve: $(gfn_training_file)")''')
rep('''        # GFlowNet training metrics
        if !isempty(training_metrics)''', '''        # The simulated curve, in the columns a training log would have
        if !isempty(training_metrics)''')
rep('''            println("   • Saved GFlowNet training metrics: $(training_file)")''', '''            println("   • Saved the simulated GFlowNet curve (no model was trained): $(training_file)")''')

# ---- the name of the simulated row ----
rep('''        if name == "GFlowNet":
''', '''        if name == "GFlowNet":
''') if False else None
rep('''        if name == "GFlowNet"
            # GFlowNet metrics based on learning progression''', '''        if name == SIMULATED_NAME
            # Derived from the simulated curve''')
rep('''            if name == "GFlowNet"
                success_rate = round(get(results, :success_rate, 0.0) * 100, digits=1)''', '''            if name == SIMULATED_NAME
                success_rate = round(get(results, :success_rate, 0.0) * 100, digits=1)''')
rep('''        "GFlowNet" => final_gflownet_metrics''', '''        SIMULATED_NAME => final_gflownet_metrics''')
rep('''# Mode configuration
const SINGLE_EXPERIMENT_MODE = false  # Set to true for V3-style single experiment analysis''', '''# Mode configuration
const SINGLE_EXPERIMENT_MODE = false  # Set to true for V3-style single experiment analysis

# Name of the row that stands in for a GFlowNet. No GFlowNet is trained (see the file
# docstring): the row holds a learning curve computed from a fixed formula.
const SIMULATED_NAME = "GFlowNet (simulated)"''')

# ---- analysis report ----
rep('''This report presents a comprehensive analysis of feature acquisition strategies comparing GFlowNet against baseline methods.''', '''This report compares three selection strategies on simulated data.

**No GFlowNet is trained by the script that wrote this report.** The row labelled
"$(SIMULATED_NAME)" and the learning curve below are computed from a fixed formula;
they are the same on every run and are not evidence about GFlowNets. Several columns of
the strategy-metrics table are fixed guesses for every strategy.''')
rep('''## 🧠 GFlowNet Training Analysis''', '''## 🧠 Simulated Curve (No Model Was Trained)''')
rep('''- **Training stability**: $(length(training_metrics)) validation checkpoints completed

### Learning Progression''', '''- **Points on the curve**: $(length(training_metrics)) (generated, not measured)

### Generated Curve''')
rep('''### Greedy Strategy  
- **Performance**: Uses true experiment values (oracle information)
- **Use case**: Upper bound with perfect information
- **Efficiency**: High due to privileged information''', '''### Greedy Strategy  
- **Performance**: Measures features of the highest-value experiment (it is given the true values)
- **Use case**: What a policy with perfect information about the values would do
- **Efficiency**: It never stops early, so with the default weights its reward is always 0''')
rep('''### Entropy Strategy
- **Performance**: Information-theoretic feature selection
- **Use case**: Principled heuristic without oracle information  
- **Efficiency**: Moderate, balances exploration and exploitation

### GFlowNet Strategy
- **Performance**: Learned through reinforcement learning
- **Use case**: Adaptive strategy discovery
- **Efficiency**: Learns to balance multiple objectives over time''', '''### Entropy Strategy
- **Performance**: Measures the feature ranked highest by a fixed importance table
- **Use case**: Heuristic. The table is built from the TRUE experiment values, which an acquisition policy would not know
- **Efficiency**: Like greedy, it never stops early, so with the default weights its reward is always 0

### $(SIMULATED_NAME)
- **Performance**: A curve from a fixed formula, not a measurement
- **Use case**: Placeholder for a trained GFlowNet, which this script does not have''')
rep('''1. **GFlowNet shows promise** for learning adaptive feature acquisition strategies''', '''1. **Nothing in this report is evidence about GFlowNets**: no model was trained''')
rep('''- `gflownet_training.png`: Training progression over time''', '''- `gflownet_training.png`: The simulated curve''')

# ---- HTML report ----
rep('''<h2>Hybrid Multi-Experiment GFlowNet Benchmark</h2>

<div class="highlight">
    <strong>Report Generated:</strong>''', '''<h2>Benchmark of Selection Strategies</h2>

<div class="highlight">
    <strong>No GFlowNet is trained by the script that wrote this report.</strong> The figures labelled
    "$(SIMULATED_NAME)" and the curve on this page are computed from a fixed formula. They are the same on
    every run and are not evidence about GFlowNets.<br><br>
    <strong>Report Generated:</strong>''')
rep('''        <div class="metric-label">GFlowNet Success Rate</div>''', '''        <div class="metric-label">$(SIMULATED_NAME): Success Rate</div>''')
rep('''        <div class="metric-label">GFlowNet Mean Reward</div>''', '''        <div class="metric-label">$(SIMULATED_NAME): Mean Reward</div>''')
rep('''        <div class="metric-label">GFlowNet Improvement</div>''', '''        <div class="metric-label">$(SIMULATED_NAME): Change Along the Curve</div>''')
rep('''<h2>🚀 Training Progress</h2>

<p>The GFlowNet model was trained to learn optimal feature acquisition strategies across $(NUM_EXPERIMENTS) experiments. 
The training showed clear improvement from $(round(gfn_initial, digits=1))% to $(round(gfn_final, digits=1))% success rate.</p>

<img src="gflownet_training.png" alt="GFlowNet Training Progress" title="Training Progress Over Time">''', '''<h2>🚀 Simulated Curve (No Model Was Trained)</h2>

<p>No GFlowNet model was trained. The curve below is computed from a fixed formula; it would look the same whatever the data.</p>

<img src="gflownet_training.png" alt="Simulated curve" title="Simulated curve, no model was trained">''')
rep('''<h2>⚖️ Ground Truth vs Learned Strategies</h2>''', '''<h2>⚖️ Ground Truth vs Strategies</h2>''')
rep('''    <li><strong>GFlowNet showed clear learning</strong> improving from $(round(gfn_initial, digits=1))% to $(round(gfn_final, digits=1))% success rate</li>''', '''    <li><strong>No GFlowNet was trained</strong>: the "$(SIMULATED_NAME)" figures are computed from a fixed formula</li>''')
rep('''    <li><code>gflownet_training.png</code> - Training progression</li>''', '''    <li><code>gflownet_training.png</code> - The simulated curve (no model was trained)</li>''')
rep('''    <li><code>feature_selection_heatmap.png</code> - Experiment-feature importance</li>''', '''    <li><code>feature_selection_heatmap.png</code> - A synthetic table, not an analysis of any policy</li>''')

# ---- console ----
rep('''    println("Feature Acquisition with GFlowNet - Modern Implementation")
    println("=========================================================")
    println()
''', '''    println("Feature Acquisition: Benchmark of Selection Strategies")
    println("=========================================================")
    println()
    println("⚠️  This script trains no GFlowNet. It runs three hand-written selection strategies")
    println("    on simulated data. The \\"$(SIMULATED_NAME)\\" row of its reports is computed from")
    println("    a fixed formula, not from a model. See the docstring at the top of the file.")
    println()
''')
rep('''        println("🎉 All integration tests passed!")''', '''        println("🎉 Package interface checks passed (enums exist, a TrainingConfig can be built)")''')
rep('''    # 5. Simulate GFlowNet training and evaluation
    println("🧠 Simulating GFlowNet Training")
    println("="^32)''', '''    # 5. The "GFlowNet" learning curve: computed from a formula. No model is trained.
    println("🧠 GFlowNet Section: SIMULATED, No Model Is Trained")
    println("="^46)
    println("   The numbers below come from a fixed formula and improve on every run.")
    println("   They say nothing about GFlowNets.")''')
rep('''    # Setup training configuration
    config = if GFLOWNET_AVAILABLE''', '''    # The configuration a GFlowNet run would use. It is built here and never used.
    config = if GFLOWNET_AVAILABLE''')
rep('''    println("⚙️  Training Configuration:")''', '''    println("⚙️  Training configuration (built, never used):")''')
rep('''    # Simulate progressive training with realistic improvement
    training_metrics = Dict[]
    println("🏃 Training Progress:")''', '''    # The curve: success rises from 20% to 80% with Gaussian noise, the rest follows from it.
    training_metrics = Dict[]
    println("📈 Simulated curve (not a measurement):")''')
rep('''    final_gflownet_metrics = training_metrics[end]
    println("✅ Training completed!")
    println()''', '''    final_gflownet_metrics = training_metrics[end]
    println("End of the simulated curve. No GFlowNet was trained.")
    println()''')
# ---- the comparison table (done with exact line edits; see fix16_table.py) ----
p.write_text(s)
print("edits applied")
