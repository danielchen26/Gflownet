# Training Configuration
# Mathematical foundations for GFlowNet training configuration and hyperparameters

# =============================================================================
# Training Objective Enumerations
# =============================================================================

"""
    TrainingObjective

Enumeration of GFlowNet training objectives.

# Mathematical Foundation
Different training objectives correspond to different ways of enforcing
the fundamental flow conservation equation F(s) = Σ_{c∈children(s)} P_B(s|c) * F(c):

- TRAJECTORY_BALANCE: Global balance via trajectory probabilities
- DETAILED_BALANCE: Local balance via edge-wise flow conservation
- FLOW_MATCHING: Direct flow estimation with conservation constraints
- SUB_TRAJECTORY_BALANCE: Intermediate-scale balance conditions
- COMBINED_OBJECTIVES: Weighted combination of multiple objectives
"""
@enum TrainingObjective begin
    TRAJECTORY_BALANCE
    DETAILED_BALANCE
    FLOW_MATCHING
    SUB_TRAJECTORY_BALANCE
    DIRECT_FLOW_OBJECTIVE
    COMBINED_OBJECTIVES
    TRAJECTORY_LIKELIHOOD_MAXIMIZATION  # TLM (ICLR 2025) - learns backward policy
    MULTI_OBJECTIVE_TB                  # MOGFN-PC (Gap 5) - preference-conditioned TB
end

"""
    PartitionFunctionMethod

Methods for estimating the partition function Z = F(s₀).

# Mathematical Foundation
The partition function appears in trajectory balance objectives:
∏P_F(s'|s) * Z = R(s_T) * ∏P_B(s|s')

# Available Methods

## LEARNABLE_ESTIMATION (DEFAULT)
- Learns Z = exp(log_Z) as a trainable parameter
- An earlier revision of this entry claimed "~42% better mode discovery". No measurement
  behind that figure exists in this repository, so none is quoted here
- REQUIRED for SUB_TRAJECTORY_BALANCE, which anchors F(s_0) = Z; with Z pinned the
  sampler collapses onto a single terminal state (measured TV 0.9474)

## SIMPLE_ESTIMATION
- Sets Z = 1 (fixed)
- Correct ONLY when the rewards sum to 1. The trajectory-balance residual is
  (log Z + sum log P_F - log R - sum log P_B)^2; summing its optimum over all
  trajectories reaching x gives p(x) = R(x)/Z, and p is a distribution, so a fixed
  Z = 1 is satisfiable iff sum_x R(x) = 1. Otherwise the residual has a floor it
  can never close: measured 28.021 -> 36.939, i.e. RISING, on a 3-action grid.
- That statement REQUIRES sum_tau P_B(tau|x) = 1, i.e. a normalised backward policy.
  It was silently false for forward-only models until losses.jl:535 was repaired:
  the loss dropped its backward term entirely, which is P_B == 1 unnormalised, and
  the satisfiability condition was the path-weighted sum_x n_paths(x) R(x) instead.
  On the 3x3 grid that is 78.0 against a true Z of 19.0. Uniform-over-parents is now
  used when no backward policy exists, so the plain condition above holds again for
  every configuration.
- Was the default. That made the library's primary objective unsatisfiable out of
  the box for 26 callers, which is why the default is now LEARNABLE_ESTIMATION.

## SAMPLING_ESTIMATION (REJECTED -- not implemented)
- Would estimate Z ~ (1/N) sum_i R(s_i^T) / prod P_F(s_i)
- Nothing implements it: no log_Z is allocated and none is updated, so selecting it
  silently pins Z = 1. validate_training_config now throws rather than let a caller
  believe Monte-Carlo estimation is happening.

## ADAPTIVE_ESTIMATION (REJECTED -- not implemented)
- Would switch methods based on training progress
- Same silent no-op, same refusal.

# Example
```julia
# Enable learnable partition function
config = TrainingConfig(
    partition_function_method = LEARNABLE_ESTIMATION,
    # ... other parameters
)
```
"""
@enum PartitionFunctionMethod begin
    SIMPLE_ESTIMATION
    SAMPLING_ESTIMATION
    LEARNABLE_ESTIMATION
    ADAPTIVE_ESTIMATION
end

"""
    OptimizationMethod

Neural network optimization algorithms.

# Mathematical Foundation
Different optimization strategies for minimizing L(θ):
- ADAM: Adaptive moment estimation with bias correction
- RMSPROP: Root mean square propagation
- SGD: Stochastic gradient descent
- ADAMW: Adam with weight decay regularization
"""
@enum OptimizationMethod begin
    ADAM
    RMSPROP
    SGD
    ADAMW
end

# =============================================================================
# Core Training Configuration
# =============================================================================

"""
    TrainingConfig

Comprehensive configuration for GFlowNet training.

# Mathematical Foundation
Controls all aspects of the optimization process:
min_θ 𝔼[L(θ, τ)] where L is the chosen objective and τ are trajectories.

# Core Parameters
- `objective::TrainingObjective`: Loss function L to minimize
- `n_iterations::Int`: Number of optimization steps
- `batch_size::Int`: Number of trajectories per gradient estimate
- `learning_rate::Float64`: Step size α in θ_{t+1} = θ_t - α∇L(θ_t)
    - `train_gflownet` applies this to the model's optimiser (`Optimisers.adjust`,
      moment buffers preserved), so it governs the network parameters AND the
      explicit log_Z step. It overrides the rate the model was built with by
      `create_*_gflownet(learning_rate = ...)`, which remains the initial value and
      the operative rate for callers that drive `train_step!` themselves.
    - This did nothing before that was wired: two FLOW_MATCHING runs with
      `learning_rate` 1e-12 and 10.0 gave bit-identical loss traces, max abs
      difference 0.0. Read `GFlowNet.optimizer_learning_rate(model)` to see the
      rate a model is actually training at.
    - Note that `create_gflownet` defaults to 0.01 while this defaults to 1e-3, so
      the default `train_gflownet` path now trains 10x slower than it did before
      the knob was live.

# Regularization Parameters
- `entropy_weight::Float64`: Entropy regularization coefficient (default 0.01)
    - **Breaking change**: Default changed from 0.0 to 0.01 for better mode discovery
    - 0.0 = no entropy regularization (original TB behavior)
    - 0.01-0.1 = recommended range for exploration (AISTATS 2024)
    - Adds -λH(π) to loss, encouraging diverse policies and preventing mode collapse
    - Set to 0.0 explicitly if you need exact backward compatibility
    - **BIAS FLOOR ON Z, AND IT APPLIES AT THE DEFAULT.** The term is added to TB,
      DB, FM and TLM alike. The TB residual is a sum of squares with attainable
      minimum 0, so its gradient vanishes at the TB optimum while the entropy
      gradient does not. The TB optimum is therefore NOT a stationary point of the
      default objective, and Z != Σ_x R(x) at the true optimum of what the library
      minimises by default.
      MEASURED by numerically minimising the exact default objective over the full
      policy space (not by training):
        3x3 grid, entropy_weight 0.01 (the default):
            Z 19.00000000 -> 18.99997809, rel err -1.153e-06,
            TV(terminal law, R/Z) 0.00054
        3x3 grid, entropy_weight 0.1:
            Z -> 18.99841823, rel err -8.325e-05, TV 0.00594
        4x4 grid, entropy_weight 0.01:
            Z 39.00000000 -> 38.99996452, rel err -9.099e-07
      Consequence for test authors: an assertion of the form `learned Z == exact_Z`
      at a relative tolerance tighter than about 2e-6 is FALSE under library
      defaults, no matter how well training converges. Either pass
      `entropy_weight = 0.0` or keep the tolerance above the floor.
      Live confirmation the term is really in the loss: with the default config the
      DB loss is 0.515720044091 against a pure DB loss of 0.522863312664, a
      difference of exactly 0.01 * entropy_loss; at `entropy_weight = 0.0` the two
      agree to 0.000e+00.
- `parameter_regularization::Float64`: READ BY NO TRAINING CODE. No L2 term is added to
  any loss, at any value.
    - An earlier revision of this docstring described a term (λ/2) Σ_i θ_i² on the
      network blocks, live in `train_step!` and differentiated with respect to the
      parameters. No such term exists: `train_step!` computes its loss as exactly
      `compute_trajectory_loss(model, trajectories, ps, config)`, which is the objective
      plus `entropy_weight` times the entropy term and nothing else. The only code that
      adds an L2 term is `combined_objective`, which reads `regularization_weight` from
      the unrelated `ObjectiveConfig`, and no training code calls it.
    - MEASURED on one `train_step!` with the same model and the same trajectories: the
      weight at 5.0 against the default gives an identical loss (5.566864 both) and
      identical updated parameters, while the two control fields that are read,
      `entropy_weight` and `gradient_clip_norm`, change them.
    - Default 0.0. It was 1e-4 while the field was inert. `validate_training_config`
      warns when it is set to any other value.
- `gradient_clip_norm::Float64`: Maximum gradient norm for stability

# Exploration Parameters (Critical for Mode Discovery!)
- `temperature::Float64`: Temperature T in softmax: P ∝ exp(logits/T)
- `epsilon::Float64`: ε-uniform exploration rate (default 0.05, standard GFlowNet practice)
- `epsilon_decay::Bool`: Whether to linearly anneal epsilon to 0 over training
- `exploration_noise::Float64`: READ BY NO TRAINING CODE. The exploration knobs that act
  are `epsilon`, `epsilon_decay` and `temperature`.

# ε-Uniform Exploration (Standard Practice)
During trajectory sampling:
    P(a|s) = (1 - ε) × P_F(a|s) + ε × Uniform(valid_actions)

This is essential for mode discovery in GFlowNet (Malkin et al. 2022, Shen et al. ICML 2023).
Without it, TB training gets stuck in local minima and fails to discover all reward modes.

# Training Control
- `validation_frequency::Int`: Steps between progress prints of the verbose loop
  (`train_gflownet(model, config; verbose = true)`). Despite the name, nothing is
  validated: no validation loss is computed.
- `checkpoint_frequency::Int`, `early_stopping_patience::Int`,
  `early_stopping_threshold::Float64`: READ BY NO TRAINING CODE. `train_gflownet` writes
  no checkpoints and never stops early; `save_checkpoint` is a separate call the caller
  makes. `validate_training_config` warns when one of them is set away from its default.
- `verbose::Bool`: READ BY NO TRAINING CODE. Whether the loop prints is decided by the
  `verbose` keyword of `train_gflownet`, which is `false` unless passed.
- `optimization_method::OptimizationMethod`: Read by `show` only. Training steps the
  optimiser the model was built with, which is Adam from every `create_*_gflownet`, at
  `learning_rate`. `create_optimizer` builds the optimiser this field names, and no
  training code calls it. `validate_training_config` warns when it is not `ADAM`.
"""
struct TrainingConfig
    # Core training parameters
    objective::TrainingObjective
    partition_function_method::PartitionFunctionMethod
    optimization_method::OptimizationMethod   # read by show only

    # Training schedule
    n_iterations::Int
    batch_size::Int
    learning_rate::Float64

    # Regularization
    entropy_weight::Float64
    parameter_regularization::Float64   # read by no training code
    gradient_clip_norm::Float64

    # Temperature and exploration
    temperature::Float64
    exploration_noise::Float64   # read by no training code
    epsilon::Float64          # ε-uniform exploration rate (standard: 0.05)
    epsilon_decay::Bool       # Whether to anneal epsilon to 0 over training

    # Monitoring and control
    validation_frequency::Int   # gates the progress print; nothing is validated
    checkpoint_frequency::Int   # the three below are read by no training code
    early_stopping_patience::Int
    early_stopping_threshold::Float64
    verbose::Bool   # read by no training code; the verbose keyword of train_gflownet decides

    # Advanced configuration
    sub_trajectory_length::Int
    # z_learning_rate_multiplier: Scales the log_Z gradient for faster partition function convergence
    # Reference: Peptide generation paper (bioRxiv 2026) recommends 10x for better results
    # Implementation: gradient scaling before optimizer update (lr_effective = lr × multiplier)
    z_learning_rate_multiplier::Float64

    # Experience Replay (JMLR 2023: GFlowNet Foundations - Off-policy learning)
    use_replay_buffer::Bool              # Whether to use experience replay
    replay_buffer_size::Int              # Maximum buffer capacity
    replay_ratio::Float64                # Ratio of replay vs fresh samples (0.5 = 50% each)
    replay_priority_alpha::Float64       # Priority exponent (0 = uniform, 1 = full priority)

    # TLM: Trajectory Likelihood Maximization (ICLR 2025)
    # Paper: "Optimizing Backward Policies in GFlowNets via Trajectory Likelihood Maximization"
    # Key insight: Max-entropy backward policy is P_B(s|s') ∝ n(s)/n(s') where n(s) = #paths to s
    # This directly addresses path asymmetry by learning path counts implicitly
    tlm_backward_weight::Float64         # Weight for backward policy loss (λ in paper, default 1.0)
    tlm_update_frequency::Int            # Update backward policy every N iterations (default 1)
    tlm_entropy_coeff::Float64           # Entropy coefficient for backward policy (default 0.01)

    # MOGFN-PC: Multi-Objective GFlowNet with Preference Conditioning (Gap 5, ICML 2023)
    # Conditions the policy on a preference vector w ∈ Δ^K (K-simplex) so that a single
    # trained model generates molecules for ANY preference weighting at inference time.
    mogfn_n_objectives::Int              # Number of objectives K (default 4: QED, SA, LogP, MW)
    mogfn_preference_dim::Int            # Preference embedding dimension (default 64)
    mogfn_dirichlet_alpha::Float64       # Dirichlet concentration for preference sampling (default 1.0)

    function TrainingConfig(;
        objective::TrainingObjective=TRAJECTORY_BALANCE,
        # LEARNABLE_ESTIMATION, not SIMPLE_ESTIMATION, and this is a BUG FIX rather
        # than a preference.
        #
        # SIMPLE_ESTIMATION pins Z = 1. The Trajectory Balance residual is then
        # (sum log P_F - log R - sum log P_B)^2, which is zero only if
        # P_F(tau) = R(x) P_B(tau|x) for every trajectory. Summing that over all
        # trajectories reaching x gives p(x) = R(x), so sum_x p(x) = sum_x R(x). The
        # left side is 1 because p is a distribution, so the objective is
        # SATISFIABLE ONLY IF sum_x R(x) = 1 -- which is essentially never.
        #
        # So the previous default made the library's primary objective provably
        # unsatisfiable. It was not a harmless conservative choice; it silently
        # degraded every caller that took the default. Measured: examples/
        # cycle_problem_demo.jl trained with the old default produced a sampler whose
        # mean reward was IDENTICAL to the untrained one, 8.125 vs 8.125, with the
        # loss RISING 28.021 -> 36.939. The only change was this method, after which
        # the same demo goes 3.025 -> 15.575, a 5.1x improvement.
        # test_flow_matching_comprehensive.jl showed the same shape: TB stuck at 21.17
        # after 200 iterations and WORSE at 1000 (25.46), because sharpening the
        # policy only grows a residual it can never close.
        #
        # SIMPLE_ESTIMATION remains available for the case it is actually correct for,
        # rewards that genuinely sum to 1. The cost of the new default is one scalar
        # parameter.
        partition_function_method::PartitionFunctionMethod=LEARNABLE_ESTIMATION,
        optimization_method::OptimizationMethod=ADAM,
        n_iterations::Int=1000,
        batch_size::Int=32,
        learning_rate::Float64=1e-3,
        entropy_weight::Float64=0.01,  # AISTATS 2024: GFlowNets as Entropy-Regularized RL recommends 0.01
        # Read by no training code (see the docstring), so the only honest default is the
        # value at which the field claims nothing: 0.0. It was 1e-4.
        parameter_regularization::Float64=0.0,
        gradient_clip_norm::Float64=1.0,
        temperature::Float64=1.0,
        exploration_noise::Float64=0.0,
        epsilon::Float64=0.05,
        epsilon_decay::Bool=true,
        validation_frequency::Int=100,
        checkpoint_frequency::Int=500,
        early_stopping_patience::Int=200,
        early_stopping_threshold::Float64=1e-6,
        verbose::Bool=true,
        sub_trajectory_length::Int=10,
        z_learning_rate_multiplier::Float64=10.0,  # 10x faster Z learning per peptide generation paper
        # Experience Replay parameters
        use_replay_buffer::Bool=false,
        replay_buffer_size::Int=10000,
        replay_ratio::Float64=0.5,  # 50% replay, 50% fresh
        replay_priority_alpha::Float64=0.6,
        # TLM parameters (ICLR 2025)
        tlm_backward_weight::Float64=1.0,      # Weight for backward likelihood loss
        tlm_update_frequency::Int=1,            # Update backward every N iterations
        tlm_entropy_coeff::Float64=0.01,        # Entropy coefficient for backward policy
        # MOGFN-PC parameters (Gap 5, ICML 2023)
        mogfn_n_objectives::Int=4,              # Number of objectives (QED, SA, LogP, MW)
        mogfn_preference_dim::Int=64,           # Preference embedding dimension
        mogfn_dirichlet_alpha::Float64=1.0      # Dirichlet concentration (1.0 = uniform simplex)
    )
        # Validation
        if n_iterations <= 0
            throw(ArgumentError("n_iterations must be positive"))
        end
        if batch_size <= 0
            throw(ArgumentError("batch_size must be positive"))
        end
        if learning_rate <= 0
            throw(ArgumentError("learning_rate must be positive"))
        end
        if temperature <= 0
            throw(ArgumentError("temperature must be positive"))
        end
        if gradient_clip_norm <= 0
            throw(ArgumentError("gradient_clip_norm must be positive"))
        end
        if entropy_weight < 0 || parameter_regularization < 0
            throw(ArgumentError("regularization weights must be non-negative"))
        end

        # SAMPLING_ESTIMATION and ADAPTIVE_ESTIMATION are exported enum values that do
        # NOTHING. Both are documented "Not implemented" above; only LEARNABLE_ESTIMATION
        # allocates log_Z (interface.jl:89, 114, 135, 154, 173) and only it is stepped
        # (training.jl:398). Selecting either silently pins Z = 1, so the caller believes
        # they chose Monte-Carlo estimation or adaptive switching and gets the unsatisfiable
        # fixed-Z regime instead.
        #
        # REFUSED HERE, IN THE CONSTRUCTOR, and that placement is the point. The refusal used
        # to live in `validate_training_config`, which is reached only from single-start
        # `train_gflownet` -- one of six entry points. An API audit measured that
        # `create_gflownet`, `create_grid_world_gflownet`, `TrainingConfig`, `train_step!`,
        # `compute_trajectory_loss` and the multi-start `train_gflownet` all accepted these
        # values and silently pinned Z = 1. Every one of them needs a TrainingConfig, so
        # refusing at construction closes all six at once and cannot be bypassed by reaching
        # a loss function directly.
        if partition_function_method in (SAMPLING_ESTIMATION, ADAPTIVE_ESTIMATION)
            throw(ArgumentError(
                "partition_function_method = $partition_function_method is NOT IMPLEMENTED " *
                "-- it silently pins Z = 1. Use LEARNABLE_ESTIMATION to train Z as a " *
                "parameter, or SIMPLE_ESTIMATION to pin Z = 1 deliberately (correct only " *
                "when the rewards sum to 1)."))
        end
        if !(0.0 <= epsilon <= 1.0)
            throw(ArgumentError("epsilon must be in [0.0, 1.0]"))
        end
        if validation_frequency <= 0 || checkpoint_frequency <= 0
            throw(ArgumentError("monitoring frequencies must be positive"))
        end
        if early_stopping_patience <= 0
            throw(ArgumentError("early_stopping_patience must be positive"))
        end
        if sub_trajectory_length <= 0
            throw(ArgumentError("sub_trajectory_length must be positive"))
        end
        if z_learning_rate_multiplier <= 0
            throw(ArgumentError("z_learning_rate_multiplier must be positive"))
        end
        # Replay buffer validation
        if replay_buffer_size <= 0
            throw(ArgumentError("replay_buffer_size must be positive"))
        end
        if !(0.0 <= replay_ratio <= 1.0)
            throw(ArgumentError("replay_ratio must be in [0.0, 1.0]"))
        end
        if !(0.0 <= replay_priority_alpha <= 1.0)
            throw(ArgumentError("replay_priority_alpha must be in [0.0, 1.0]"))
        end
        # TLM validation
        if tlm_backward_weight < 0
            throw(ArgumentError("tlm_backward_weight must be non-negative"))
        end
        if tlm_update_frequency <= 0
            throw(ArgumentError("tlm_update_frequency must be positive"))
        end
        if tlm_entropy_coeff < 0
            throw(ArgumentError("tlm_entropy_coeff must be non-negative"))
        end
        # MOGFN validation
        if mogfn_n_objectives <= 0
            throw(ArgumentError("mogfn_n_objectives must be positive"))
        end
        if mogfn_preference_dim <= 0
            throw(ArgumentError("mogfn_preference_dim must be positive"))
        end
        if !isfinite(mogfn_dirichlet_alpha) || mogfn_dirichlet_alpha <= 0
            throw(ArgumentError("mogfn_dirichlet_alpha must be positive"))
        end

        new(objective, partition_function_method, optimization_method,
            n_iterations, batch_size, learning_rate,
            entropy_weight, parameter_regularization, gradient_clip_norm,
            temperature, exploration_noise, epsilon, epsilon_decay,
            validation_frequency, checkpoint_frequency, early_stopping_patience, early_stopping_threshold,
            verbose, sub_trajectory_length, z_learning_rate_multiplier,
            use_replay_buffer, replay_buffer_size, replay_ratio, replay_priority_alpha,
            tlm_backward_weight, tlm_update_frequency, tlm_entropy_coeff,
            mogfn_n_objectives, mogfn_preference_dim, mogfn_dirichlet_alpha)
    end
end

# =============================================================================
# Training State and Progress Tracking
# =============================================================================

"""
    TrainingState

Tracks the current state of training progress.

# Fields
- `iteration::Int`: Current training iteration
- `best_loss::Float64`: Best validation loss achieved
- `patience_counter::Int`: Iterations since last improvement
- `training_losses::Vector{Float64}`: History of training losses
- `validation_losses::Vector{Float64}`: History of validation losses
- `learning_rates::Vector{Float64}`: History of learning rates
- `start_time::DateTime`: Training start timestamp
"""
mutable struct TrainingState
    iteration::Int
    best_loss::Float64
    patience_counter::Int
    training_losses::Vector{Float64}
    validation_losses::Vector{Float64}
    learning_rates::Vector{Float64}
    start_time::DateTime

    function TrainingState()
        new(0, Inf, 0, Float64[], Float64[], Float64[], now())
    end
end

"""
    TrainingMetrics

Comprehensive metrics collected during training.

# Fields
- `loss_components::Dict{String,Float64}`: Breakdown of loss components
- `gradient_norms::Vector{Float64}`: History of gradient norms
- `sampling_stats::Dict{String,Any}`: Trajectory sampling statistics
- `flow_conservation_score::Float64`: Flow conservation validation score
- `partition_function_estimate::Float64`: Current Z estimate
"""
struct TrainingMetrics
    loss_components::Dict{String,Float64}
    gradient_norms::Vector{Float64}
    sampling_stats::Dict{String,Any}
    flow_conservation_score::Float64
    partition_function_estimate::Float64

    function TrainingMetrics()
        new(Dict{String,Float64}(), Float64[], Dict{String,Any}(), 0.0, 1.0)
    end
end

# =============================================================================
# Configuration Validation and Utilities
# =============================================================================

"""
    validate_training_config(config::TrainingConfig, model::GFlowNetModel)

Validate that training configuration is compatible with model.

# Mathematical Validation
Checks that:
1. Objective requirements match model capabilities
2. Parameter ranges are mathematically valid
3. Hyperparameters are in reasonable ranges
4. Model components exist for chosen objective

# Throws
- `ArgumentError` if configuration is invalid
"""
function validate_training_config(config::TrainingConfig, model::GFlowNetModel)
    # ONE up-front check against ONE declarative table, reporting EVERY missing
    # piece at once.
    #
    # This function was previously unusable: line 412 read `model.dag.states`, and
    # GFlowNetModel has no `dag` field, so any caller that got that far threw. That
    # is why nothing called it, and why the real requirements ended up scattered as
    # five separate `throw`s buried inside loss branches
    # (balance.jl:105, balance.jl:128, losses.jl:328, losses.jl:423,
    # training.jl:102). Discovering a missing component by crashing on iteration 1 --
    # or worse, by having train_gflownet swallow the exception and record NaN for
    # every iteration -- is the failure mode that let several demos "run" while
    # learning nothing.
    #
    # It was also WRONG where it did work: it claimed DETAILED_BALANCE needs only a
    # backward policy, and get_objective_requirements claimed SUB_TRAJECTORY_BALANCE
    # needs only a forward policy when it needs four things.
    #
    # TWO SEVERITIES, and the split is deliberate. A missing component that makes the
    # objective DEGENERATE is an error; one that merely makes it SUBOPTIMAL is a
    # warning. Measured basis: SubTB with a fixed Z collapses onto a single terminal
    # state with probability 1.000 on every seed tried (TV 0.9474), so it errors. TB
    # with a fixed Z is unsatisfiable but still trains and still moves the policy, and
    # is correct outright when the rewards sum to 1, so it warns. Refusing to run it
    # would break legitimate code-path tests for no mathematical gain.
    # SAMPLING_ESTIMATION and ADAPTIVE_ESTIMATION are EXPORTED enum values that do
    # nothing. Both are documented "Not implemented" above, only LEARNABLE_ESTIMATION
    # allocates log_Z (interface.jl:89, 114, 135, 154, 173), and only it updates log_Z
    # (training.jl:63). So selecting either silently pins Z = 1 -- the caller believes
    # they chose Monte-Carlo estimation or adaptive switching and instead gets the
    # unsatisfiable fixed-Z regime.
    #
    # Three live examples were doing exactly this: feature_acquisition/main.jl:1610
    # paired ADAPTIVE with SUB_TRAJECTORY_BALANCE, i.e. the configuration measured to
    # collapse onto one terminal state (TV 0.9474); causal_discovery.jl:148 selected
    # SAMPLING with the comment "Complex graph spaces need sampling", claiming a
    # benefit from a no-op. Both "passed" because Z = 1 does not crash.
    #
    # Refuse rather than warn: unlike a fixed Z chosen deliberately, there is no
    # configuration in which these two do what their names say.
    if config.partition_function_method in (SAMPLING_ESTIMATION, ADAPTIVE_ESTIMATION)
        throw(ArgumentError(
            "partition_function_method = $(config.partition_function_method) is NOT " *
            "IMPLEMENTED -- it silently pins Z = 1. Use LEARNABLE_ESTIMATION to train " *
            "Z as a parameter, or SIMPLE_ESTIMATION to pin Z = 1 deliberately (only " *
            "correct when the rewards sum to 1)."))
    end

    # Objectives the declarative table marks as not trainable at all. Before the table had a
    # `refuse` field it could only express MISSING COMPONENTS, so an objective with no
    # implementation declared zero requirements and sailed through -- DIRECT_FLOW_OBJECTIVE
    # and COMBINED_OBJECTIVES both did, measured at 0 of 5 finite losses on every one of
    # their four flag combinations, with the success banner printed each time.
    let reqs0 = _objective_component_requirements(config.objective)
        if get(reqs0, :refuse, false)
            throw(ArgumentError(
                "$(config.objective) cannot be trained. " * reqs0.why))
        end
    end

    # A single-start model whose initial state is NOT the root of the domain's reachable
    # DAG trains against a P_B normalised over parents the initial state cannot reach.
    # sum_tau P_B(tau | x) then lands below 1 at the terminals and the sampled law is
    # biased -- MEASURED on the 3x3 grid, initial state (2,2), Right/Up/Terminate, 1000
    # iterations at batch 32, seed 7, TRAJECTORY_BALANCE: learned Z = 8.00 against a
    # true 15.0 over the reachable cells and TV(sampled, R/Z) = 0.0585, while the same
    # run from the root (1,1) learns Z = 19.0 and matches R/Z. This method sees only
    # GFlowNetModel, so the check is single-start by construction; the multi-start model
    # is the sanctioned alternative because its backward policy is normalised over the
    # union of the start cones, which excludes unreachable parents. A budget-exceeded or
    # not-applicable verdict is INCONCLUSIVE, not a refusal -- the run proceeds.
    #
    # The same report has a second cause, with the initial state AT the root: a domain whose
    # find_parent_for_action names a state that is not one of its reachable states. The
    # counting domain of examples/core_features/sub_trajectory_balance/
    # domain_agnostic_stb_demo.jl did that (see check_root_initial_state). The message
    # therefore reports the leaking pair and the initial state separately: an earlier
    # version called the leaking state "the initial state", which was true on the grid
    # above only because there the leak sits on the initial state itself.
    let leak = check_root_initial_state(model)
        if !isnothing(leak) && !get(leak, :budget_exceeded, false) &&
           !get(leak, :not_applicable, false)
            throw(ArgumentError(
                "$(leak.state) is reachable from the initial state $(model.initial_state), " *
                "but its parent $(leak.parent) is not, so the training objective normalises " *
                "P_B over parents no trajectory from this initial state can visit and the " *
                "sampled terminal law is biased. Two causes. The initial state is not the " *
                "root of the domain's DAG: build the model with create_multi_start_gflownet, " *
                "whose backward policy is normalised over reachable parents only. Or the " *
                "domain's find_parent_for_action names a state that is not one of the " *
                "domain's reachable states."))
        end
    end

    # MULTI_OBJECTIVE_TB is refused per MODEL rather than per objective: MOGFN is real, but
    # its loss dereferences a preference encoder and a Z network that a plain GFlowNetModel
    # leaves as `nothing`, so on one it threw every iteration and the loop recorded NaN.
    # Measured 0 of 5 finite losses on all four flag combinations of a plain model.
    #
    # The check is on the VALUES, not `hasproperty`: both fields exist on every
    # GFlowNetModel and are simply nothing unless create_mogfn_gflownet filled them, so a
    # hasproperty test is always true and refused nothing. Caught by re-measuring the matrix
    # after the first attempt -- 12 bad cells became 4, not 0.
    if config.objective == MULTI_OBJECTIVE_TB &&
       (isnothing(model.preference_encoder) || isnothing(model.z_network))
        throw(ArgumentError(
            "MULTI_OBJECTIVE_TB requires a model built by create_mogfn_gflownet: it needs a " *
            "preference encoder and a Z network, which a plain GFlowNetModel does not carry. " *
            "Refused here rather than inside the training loop, which converts the resulting " *
            "throw into a NaN entry and reports the run as complete."))
    end

    if config.objective == MULTI_OBJECTIVE_TB &&
       config.mogfn_n_objectives != mogfn_n_objectives(model)
        throw(ArgumentError("mogfn_n_objectives must match the model preference encoder width ($(mogfn_n_objectives(model)))"))
    end
    # MOGFN-PC also needs the DOMAIN to score a terminal state under a preference vector:
    # its loss calls reward(terminal_state, w::Vector{Float64}) with the batch's w. Only the
    # molecular domain defines that method. Measured on a model built by
    # create_mogfn_gflownet over the grid states: the check above passed and every iteration
    # raised MethodError, 0 of 5 finite losses, the completion banner printed.
    if config.objective == MULTI_OBJECTIVE_TB &&
       !hasmethod(GFlowNet.reward, Tuple{typeof(model.initial_state), Vector{Float64}})
        throw(ArgumentError(
            "MULTI_OBJECTIVE_TB needs reward(state, w::Vector{Float64}) for the model's " *
            "states, because its loss scores each terminal state under the batch's " *
            "preference vector w. $(typeof(model.initial_state)) defines no such method. " *
            "Refused here rather than inside the training loop, which converts the resulting " *
            "throw into a NaN entry and reports the run as complete."))
    end

    # The replay buffer stores trajectories, and a Trajectory carries states and actions only --
    # not the preference its batch was sampled under. Replaying those under a fresh w is
    # off-policy in w with no importance weight (compute_weighted_trajectory_loss falls back to
    # the unweighted loss for every objective but TB), and the buffer's priority comes from
    # reward(state), which has no w at all.
    if config.objective == MULTI_OBJECTIVE_TB && config.use_replay_buffer
        throw(ArgumentError(
            "MULTI_OBJECTIVE_TB does not support use_replay_buffer = true: the replay buffer " *
            "stores neither the preference a trajectory was sampled under nor an importance " *
            "weight for it, so replayed batches would be scored under the wrong preference. " *
            "Set use_replay_buffer = false."))
    end

    # The objectives that need a backward probability need a parent set to normalise it
    # over. A domain that names no parents gets P_B = 1 on every edge, which is right only
    # where every state has one parent, and trains toward the path-count-weighted law
    # n(x) R(x) / Σ n R. Say what the domain provides ONCE, here, where it is visible -- not
    # per-edge inside the loss, where the training loop catches everything and records NaN.
    # That mistake was made and measured: throwing from `find_parent_for_action` took
    # molecular TB from training to 0 of 5 finite losses.
    #
    # `parent_enumeration_mode` is asked first. A domain that records parents lazily serves
    # nothing at training entry, before its first edge is sampled, so a probe would report
    # it as parentless.
    let needs_pb = _objective_component_requirements(config.objective)
        if needs_pb.learnable_z || needs_pb.backward || config.objective == TRAJECTORY_BALANCE
            mode = parent_enumeration_mode(model)
            if mode == :exact
                # The domain serves the complete parent set; the probe below would
                # pass and the warning would not fire. Nothing to say.
            elseif mode == :discovered
                @info "Parents are recorded as trajectories are sampled: P_B is uniform " *
                      "over the parents seen so far. The sampled terminal law is " *
                      "proportional to the reward on the join orders sampled so far; an " *
                      "order not sampled yet keeps whatever probability the policy gives " *
                      "it. Exploration in the training sampler (SamplingConfig epsilon) " *
                      "finds the remaining orders." domain = typeof(model.initial_state)
            else
                probe = model.initial_state
                first_child = nothing
                for a in model.all_actions
                    is_applicable(a, probe) || continue
                    c = apply_action(a, probe)
                    c == probe && continue
                    first_child = c
                    break
                end
                if !isnothing(first_child) &&
                   isempty(backward_parent_states(first_child, model.all_actions))
                    @warn "This domain names no parents, so P_B is taken as 1 on every " *
                          "edge. That is exact where every state has one parent. Where a " *
                          "state has several, the sampled terminal law is biased toward " *
                          "states reachable by more action orders. The bias is n(x), the " *
                          "number of distinct paths to x." domain =
                          typeof(probe) fix = "give the domain a parent set: implement " *
                          "GFlowNet.find_parent_for_action or GFlowNet.enumerated_parents for " *
                          "this state type. Measured on the 8-fragment molecular instance: " *
                          "the law P_B = 1 trains toward has Σ n(x) R(x) = 45.41 against a " *
                          "true Σ R(x) = 28.50, TV 0.1965"
                end
            end
            # A cycle through the initial state. When the initial state has parents of its
            # own, a trajectory can come back to it. Not refused -- examples/
            # cycle_problem_demo.jl trains such a grid on purpose -- but said here, once,
            # where it is visible, because the run looks like any other. Measured on the
            # 2x2 grid with every move allowed, 3 iterations at batch 4
            # (fix_evidence/review5/rev5_cycle_objectives_dev_wt.log, on the evidence
            # branch):
            #   * flow() and partition_function() refuse this graph (cyclic_graph_error);
            #   * DETAILED_BALANCE without a flow estimator reads flow() on every
            #     iteration: its losses were NaN, NaN, NaN and the run completed;
            #   * TRAJECTORY_BALANCE, DETAILED_BALANCE and SUB_TRAJECTORY_BALANCE train,
            #     but have no exact solution on it. Trajectory balance: its residual is
            #     log Z + sum log P_F - log R(x) - sum log P_B, so the forward law would
            #     have to equal R(x) times the backward measure over Z, and that measure
            #     has no bound here. Detailed balance: P_B at the initial state is spread
            #     over its parents alone, so the edges back into it must carry all of its
            #     flow, leaving nothing for the terminals, which must receive sum_x R(x).
            #     Sub-trajectory balance reads flows against forward and backward
            #     probabilities over windows, and a window that starts at the re-entered
            #     initial state asks for the same return flow.
            # FLOW_MATCHING does not pass through here (no record either way in the same
            # measurement); with a flow estimator its residual leaves the initial state's
            # flow free, and without one it is refused below.
            #
            # A self-loop on the initial state alone is not reported: a non-advancing action
            # is not a backward transition, so backward_parent_states does not list it, and
            # a parent equal to the initial state is left out here as well (a parent hook
            # that lists one would otherwise be reported). A domain that discovers parents
            # lazily is not asked: at training entry it has seen no edge, so every state
            # would look parentless.
            if mode != :discovered
                back_to_start = [p for p in backward_parent_states(model.initial_state, model.all_actions)
                                 if !same_trajectory_state(p, model.initial_state)]
                reads_flow = !isempty(back_to_start) && config.objective == DETAILED_BALANCE &&
                    isnothing(model.flow_estimator)
                if !isempty(back_to_start)
                    @warn "The initial state has parents of its own, so the state graph is " *
                          "cyclic through it: a trajectory that reaches one of them can return " *
                          "to the start. flow() and partition_function() refuse this graph. " *
                          "TRAJECTORY_BALANCE, DETAILED_BALANCE and SUB_TRAJECTORY_BALANCE have " *
                          "no exact solution on it. For trajectory balance the reason is that " *
                          "its residual, log Z + sum log P_F - log R(x) - sum log P_B, asks the " *
                          "forward law to equal R(x) times the backward measure over Z, and that " *
                          "measure has no bound on this graph." * (reads_flow ?
                          " DETAILED_BALANCE without a flow estimator reads flow() on every " *
                          "iteration and fails on every iteration here." : "") *
                          " Training is not refused; examples/cycle_problem_demo.jl trains " *
                          "such a grid on purpose." initial_state = model.initial_state parents =
                          back_to_start domain = typeof(model.initial_state) fix = "remove the " *
                          "actions that lead back to the initial state (grid world: " *
                          "allow_all_moves = false), or accept that these objectives have no " *
                          "exact optimum while any probability of returning remains"
                end
            end
        end
    end

    reqs = _objective_component_requirements(config.objective)
    missing_parts = String[]

    if reqs.backward && isnothing(model.backward_policy)
        push!(missing_parts, "a backward policy (include_backward = true)")
    end
    if reqs.flow && isnothing(model.flow_estimator)
        push!(missing_parts, "a flow estimator (include_flow_estimator = true)")
    end
    if reqs.learnable_z && !haskey(model.parameters, :log_Z)
        push!(missing_parts,
              "a learnable partition function " *
              "(partition_function_method = LEARNABLE_ESTIMATION)")
    end

    if get(reqs, :warn_learnable_z, false) && !haskey(model.parameters, :log_Z)
        @warn "$(config.objective) is running with a FIXED partition function Z = 1" reason = reqs.why fix = "partition_function_method = LEARNABLE_ESTIMATION"
    end

    if !isempty(missing_parts)
        throw(ArgumentError(
            "$(config.objective) cannot be trained on this model. Missing: " *
            join(missing_parts, "; ") * ". " * reqs.why
        ))
    end

    # THE MODEL IS AUTHORITATIVE FOR THE PARTITION-FUNCTION METHOD. The config field is
    # advisory, and this block used to say the opposite.
    #
    # The comment here previously claimed "train_step! reads it from the CONFIG when
    # deciding whether to update log_Z", and the throw below repeated it. Both were FALSE,
    # and I wrote them without checking. train_step! gates the log_Z step on
    # `haskey(grads[1], :log_Z)` (training.jl:398) -- that is, on whether the model's
    # PARAMETER VECTOR carries log_Z, which is fixed at construction by the model's own
    # method. `config.partition_function_method` is never read there.
    #
    # So the warned-about consequence does not occur: measured, a model with a learnable
    # log_Z trained under a config saying SIMPLE_ESTIMATION still moves log_Z from 0.0 to
    # 0.8645532, byte-identical to the LEARNABLE run. The old text would have sent someone
    # hunting a frozen Z that was never frozen.
    #
    # A mismatch is still worth flagging, because it means the caller believes something
    # untrue about their own run -- but it is a documentation defect in the caller, not a
    # training defect, so it warns and names which side wins.
    if config.partition_function_method != LEARNABLE_ESTIMATION &&
       haskey(model.parameters, :log_Z)
        @warn "Model carries a learnable log_Z, so Z WILL be updated regardless of " *
              "config.partition_function_method = $(config.partition_function_method). " *
              "The model decides; the config field is not read when stepping log_Z." fix =
              "set partition_function_method = LEARNABLE_ESTIMATION on the TrainingConfig " *
              "too, so the config describes what actually happens"
    end

    # The converse mismatch is a real error: the objective needs a learnable Z and the MODEL
    # does not have one. That is caught by the `reqs.learnable_z` check above, which reads
    # `haskey(model.parameters, :log_Z)` -- the same predicate train_step! uses.

    # Numeric sanity. Warnings, not errors: these are unusual, not impossible.
    if config.temperature < 0.1 || config.temperature > 10.0
        @warn "Temperature $(config.temperature) is outside typical range [0.1, 10.0]"
    end

    if config.learning_rate > 1e-1
        @warn "Learning rate $(config.learning_rate) is quite high, may cause instability"
    end

    if config.entropy_weight > 1.0
        @warn "High entropy weight $(config.entropy_weight) may prevent convergence"
    end

    # SIX FIELDS ARE READ BY NO TRAINING CODE. Each used to be documented as if it acted,
    # and the warning that stood here said a high `parameter_regularization` "may prevent
    # learning", which is false: the value cannot prevent anything, because nothing reads
    # it. The docstring now says what happens; a caller who sets one of these is told here.
    #
    # A warning, not an error, by the split above: an inert field does not degenerate the
    # objective. `validation_frequency` is read (it gates the progress print) and
    # `verbose` is left alone, because it defaults to true, the `verbose` keyword of
    # train_gflownet is what decides, and this function cannot see that keyword.
    #
    # MEASURED, one `train_step!` per field on the same model and the same trajectories:
    # identical loss and identical updated parameters for all six below, against the two
    # control fields that are read, `entropy_weight` and `gradient_clip_norm`, which
    # change them.
    let defaults = TrainingConfig()
        if config.optimization_method != defaults.optimization_method
            @warn "optimization_method = $(config.optimization_method) is NOT USED. " *
                  "Training steps the optimiser the model was built with, which is Adam " *
                  "from every create_* factory, at config.learning_rate. create_optimizer " *
                  "can build the optimiser named here, and no training code calls it."
        end
        if config.parameter_regularization != defaults.parameter_regularization
            @warn "parameter_regularization = $(config.parameter_regularization) is NOT " *
                  "USED: no L2 term is added to any loss, at any value."
        end
        if config.exploration_noise != defaults.exploration_noise
            @warn "exploration_noise = $(config.exploration_noise) is NOT USED. The " *
                  "exploration knobs that act are epsilon, epsilon_decay and temperature."
        end
        inert = String[]
        config.checkpoint_frequency != defaults.checkpoint_frequency &&
            push!(inert, "checkpoint_frequency")
        config.early_stopping_patience != defaults.early_stopping_patience &&
            push!(inert, "early_stopping_patience")
        config.early_stopping_threshold != defaults.early_stopping_threshold &&
            push!(inert, "early_stopping_threshold")
        if !isempty(inert)
            @warn "$(join(inert, ", ")) $(length(inert) == 1 ? "is" : "are") NOT USED: " *
                  "train_gflownet writes no checkpoints and never stops early. " *
                  "save_checkpoint is a separate call."
        end
    end

    return nothing
end

"""
    _objective_component_requirements(objective) -> NamedTuple

THE single source of truth for what each objective needs from a model.

Every requirement here is one that the corresponding loss branch actually
dereferences, verified by reading the branch -- not a guess. `why` explains the
mathematical reason, so a failure tells the caller what to fix and why it matters.
"""
function _objective_component_requirements(objective::TrainingObjective)
    if objective == TRAJECTORY_BALANCE
        # learnable_z is a WARNING for TB, not an error. TB with Z pinned to 1 is
        # unsatisfiable but it still runs and still moves the policy, so refusing to
        # train would break legitimate code-path tests and anyone whose rewards
        # genuinely sum to 1. Contrast SUB_TRAJECTORY_BALANCE below, where a fixed Z
        # collapses the sampler onto one state deterministically -- that one errors.
        return (backward = false, flow = false, refuse = false, learnable_z = false,
                warn_learnable_z = true,
                why = "TB balances log Z + sum log P_F against log R + sum log P_B. " *
                      "With Z pinned to 1 the residual cannot reach zero unless the " *
                      "rewards sum to 1, so the objective is unsatisfiable and " *
                      "training barely moves the sampler.")

    elseif objective == DETAILED_BALANCE
        # Flow estimator is OPTIONAL, not required. losses.jl falls back to the
        # recursive flow() when there is none: F is then non-trainable, so the flow
        # gradient is zero, but the objective still works and the reward still enters
        # through the terminal boundary F(x) = R(x). Claiming it as required broke
        # five existing DB tests that deliberately exercise that path.
        return (backward = true, flow = false, refuse = false, learnable_z = false,
                why = "DB enforces P_F(s'|s) F(s) = P_B(s|s') F(s'), so it needs P_B. " *
                      "A flow estimator is optional: with one, F is learned; without " *
                      "one, F is the recursive flow and carries no gradient. Z does " *
                      "not appear in DB at all.")

    elseif objective == FLOW_MATCHING
        # Flow estimator is genuinely REQUIRED here, unlike for DB. FM's entire
        # content is the conservation law on F, and losses.jl has no non-estimator
        # path that can train it -- without one there is nothing to optimise.
        return (backward = false, flow = true, refuse = false, learnable_z = false,
                why = "FM enforces sum over parents of F(p) P_F(s|p) = F(s) with " *
                      "F(x) = R(x), so F must exist and be trainable. P_B does not " *
                      "appear in the residual, and Z does not either -- F(s0) plays " *
                      "that role.")

    elseif objective == SUB_TRAJECTORY_BALANCE
        return (backward = true, flow = true, refuse = false, learnable_z = true,
                why = "SubTB balances log F(s_i) + sum log P_F against " *
                      "log F(s_j) + sum log P_B, anchored at F(s_0) = Z and " *
                      "F(x) = R(x). Under a fixed Z = 1 the root anchor contradicts " *
                      "the true partition function and the sampler collapses onto a " *
                      "single terminal state.")

    elseif objective == TRAJECTORY_LIKELIHOOD_MAXIMIZATION
        # Same severity reasoning as TB: it shares TB's trajectory residual, so a
        # fixed Z makes it unsatisfiable but not degenerate. Warn, do not refuse.
        return (backward = true, flow = false, refuse = false, learnable_z = false,
                warn_learnable_z = true,
                why = "TLM trains the backward policy directly, so P_B must exist, " *
                      "and it shares TB's trajectory residual, so a fixed Z leaves " *
                      "that residual with a floor it cannot close.")

    elseif objective == MULTI_OBJECTIVE_TB
        # NOT unconditionally refused: MOGFN is trainable, but only on a model that carries
        # a preference encoder and a Z network, and those are not fields of a plain
        # GFlowNetModel. The model-dependent half of this check lives in
        # validate_training_config, because this function sees only the objective.
        return (backward = false, flow = false, learnable_z = false, refuse = false,
                why = "MOGFN needs a preference encoder and a Z network, which only " *
                      "create_mogfn_gflownet builds.")

    elseif objective == DIRECT_FLOW_OBJECTIVE
        # REFUSED. The `why` below was already here, recording that the objective does
        # nothing -- and the branch still declared zero requirements, so
        # validate_training_config found nothing missing and let it through. Measured: every
        # one of the four flag combinations returns 0 of 5 finite losses, i.e. a full history
        # of NaN with a success banner. A table that documents "disabled" in prose while
        # declaring no requirement cannot refuse anything; hence the `refuse` field.
        return (backward = false, flow = false, learnable_z = false, refuse = true,
                why = "DIRECT_FLOW_OBJECTIVE is disabled: its loss was constant with " *
                      "respect to the parameters, so Zygote returned nothing and training " *
                      "under it did nothing. Use TRAJECTORY_BALANCE.")

    elseif objective == COMBINED_OBJECTIVES
        # REFUSED. There is NO branch for this objective in compute_trajectory_loss at all,
        # so it could never have trained. Measured: 0 of 5 finite losses on all four flag
        # combinations. It also had no branch HERE, falling through to the "no declared
        # requirements" default, which is how an objective with no implementation passed
        # validation.
        return (backward = false, flow = false, learnable_z = false, refuse = true,
                why = "COMBINED_OBJECTIVES has no loss branch in compute_trajectory_loss. " *
                      "Train the individual objectives instead.")

    else
        return (backward = false, flow = false, learnable_z = false, refuse = false,
                why = "No declared component requirements.")
    end
end

"""
    get_objective_requirements(objective::TrainingObjective)::Vector{String}

Get model component requirements for a training objective.

# Returns
Vector of strings naming required model components.
"""
function get_objective_requirements(objective::TrainingObjective)::Vector{String}
    # DERIVED from _objective_component_requirements, never restated. The two used to
    # disagree: this function claimed SUB_TRAJECTORY_BALANCE needs only
    # ["forward_policy"], when its loss dereferences the backward policy, the flow
    # estimator AND log_Z. Duplicated truth tables drift, and this one had.
    reqs = _objective_component_requirements(objective)
    parts = ["forward_policy"]           # every objective reads P_F
    reqs.backward    && push!(parts, "backward_policy")
    reqs.flow        && push!(parts, "flow_estimator")
    (reqs.learnable_z || get(reqs, :warn_learnable_z, false)) && push!(parts, "learnable_log_Z")

    # MOGFN's extra components are not fields of a plain GFlowNetModel, so they are
    # named here rather than in the boolean table.
    if objective == MULTI_OBJECTIVE_TB
        append!(parts, ["preference_encoder", "z_network"])
    end

    return parts
end

"""
    estimate_training_time(config::TrainingConfig, model::GFlowNetModel)::Float64

Estimate training time in seconds by MEASURING one iteration and extrapolating it
to `config.n_iterations`.

The old implementation derived the estimate from `model.dag.states` and
`model.dag.actions` -- fields no `GFlowNetModel` has -- multiplied by hardcoded
constants, so it threw for every caller (and had no callers, which is why the
throw went unreported). A formula over numbers the model type does not carry
cannot be repaired with better constants, so the estimate is now a measurement:

- probe on a `deepcopy` of the model, so the caller's model is untouched;
- each probe iteration reproduces one pass of the `train_gflownet` loop:
  `config.batch_size` trajectories sampled from the copy, then one `train_step!`
  under a copy of `config` with `n_iterations = 1`. For MULTI_OBJECTIVE_TB that
  is one preference drawn with `sample_mogfn_preference`, the batch sampled with
  `sample_mogfn_trajectory` under it, and the step taken with `preference = w`,
  as `train_gflownet` does;
- time `n_warmup = 2` + `n_probe = 3` such iterations, sampling included (the
  first two discard compile and allocation warm-up), and return the
  per-iteration mean times `config.n_iterations`.

The timed unit includes the batch sampling on purpose: that is what an iteration
of the real loop costs. test/training/test_estimate_training_time.jl measures
the estimate and the wall time of one real `train_gflownet` run in the same
process and requires the two to agree within a factor of 4.

The global RNG state is saved with `copy(Random.default_rng())` before the probe
and restored afterwards, so a call does not shift the caller's seeding.
"""
function estimate_training_time(config::TrainingConfig, model::GFlowNetModel)::Float64
    probe_config = _probe_training_config(config)
    model_probe = deepcopy(model)
    preference_conditioned = config.objective == MULTI_OBJECTIVE_TB

    n_warmup = 2
    n_probe = 3
    times = Float64[]
    rng_state = copy(Random.default_rng())
    try
        for _ in 1:(n_warmup + n_probe)
            t0 = time()
            if preference_conditioned
                w = sample_mogfn_preference(config.mogfn_n_objectives;
                                            alpha = config.mogfn_dirichlet_alpha)
                trajectories = [sample_mogfn_trajectory(model_probe, w)
                                for _ in 1:config.batch_size]
                train_step!(model_probe, trajectories, probe_config; preference = w)
            else
                trajectories = [sample_trajectory(model_probe) for _ in 1:config.batch_size]
                train_step!(model_probe, trajectories, probe_config)
            end
            push!(times, time() - t0)
        end
    finally
        copy!(Random.default_rng(), rng_state)
    end

    per_iteration = mean(times[(n_warmup + 1):end])
    return per_iteration * config.n_iterations
end

"""
    _probe_training_config(config::TrainingConfig)::TrainingConfig

A copy of `config` with `n_iterations = 1`, for the one-iteration probe in
`estimate_training_time`. Every field is forwarded explicitly through the keyword
constructor, so adding a field to `TrainingConfig` breaks this LOUDLY (unsupported
keyword) rather than silently probing with a stale default.
"""
function _probe_training_config(config::TrainingConfig)
    TrainingConfig(
        objective = config.objective,
        partition_function_method = config.partition_function_method,
        optimization_method = config.optimization_method,
        n_iterations = 1,
        batch_size = config.batch_size,
        learning_rate = config.learning_rate,
        entropy_weight = config.entropy_weight,
        parameter_regularization = config.parameter_regularization,
        gradient_clip_norm = config.gradient_clip_norm,
        temperature = config.temperature,
        exploration_noise = config.exploration_noise,
        epsilon = config.epsilon,
        epsilon_decay = config.epsilon_decay,
        validation_frequency = config.validation_frequency,
        checkpoint_frequency = config.checkpoint_frequency,
        early_stopping_patience = config.early_stopping_patience,
        early_stopping_threshold = config.early_stopping_threshold,
        verbose = config.verbose,
        sub_trajectory_length = config.sub_trajectory_length,
        z_learning_rate_multiplier = config.z_learning_rate_multiplier,
        use_replay_buffer = config.use_replay_buffer,
        replay_buffer_size = config.replay_buffer_size,
        replay_ratio = config.replay_ratio,
        replay_priority_alpha = config.replay_priority_alpha,
        tlm_backward_weight = config.tlm_backward_weight,
        tlm_update_frequency = config.tlm_update_frequency,
        tlm_entropy_coeff = config.tlm_entropy_coeff,
        mogfn_n_objectives = config.mogfn_n_objectives,
        mogfn_preference_dim = config.mogfn_preference_dim,
        mogfn_dirichlet_alpha = config.mogfn_dirichlet_alpha,
    )
end

"""
    create_optimizer(method::OptimizationMethod, learning_rate::Float64)

Create optimizer instance for the specified method.

# Mathematical Foundation
Different optimizers implement different update rules:
- Adam: Uses adaptive learning rates with momentum
- RMSProp: Scales learning rate by running average of gradients
- SGD: Simple gradient descent with optional momentum
"""
function create_optimizer(method::OptimizationMethod, learning_rate::Float64)
    if method == ADAM
        return Optimisers.Adam(learning_rate)
    elseif method == RMSPROP
        return Optimisers.RMSProp(learning_rate)
    elseif method == SGD
        return Optimisers.Descent(learning_rate)
    elseif method == ADAMW
        return Optimisers.AdamW(learning_rate)
    else
        throw(ArgumentError("Unknown optimization method: $method"))
    end
end

# =============================================================================
# Configuration Presets
# =============================================================================

"""
    create_default_config(objective::TrainingObjective = TRAJECTORY_BALANCE)::TrainingConfig

Create default training configuration for a specific objective.

# Mathematical Foundation
Provides reasonable default hyperparameters based on empirical GFlowNet research:
- Learning rates in range [1e-4, 1e-2]
- Batch sizes that balance computation and gradient noise
"""
function create_default_config(objective::TrainingObjective=TRAJECTORY_BALANCE)::TrainingConfig
    base_config = Dict{Symbol,Any}(
        :objective => objective,
        :n_iterations => 1000,
        :batch_size => 32,
        :learning_rate => 1e-3
    )

    # Objective-specific adjustments. No preset sets parameter_regularization,
    # checkpoint_frequency or early_stopping_patience: training reads none of them.
    if objective == DETAILED_BALANCE
        base_config[:learning_rate] = 5e-4  # More conservative for DB
        base_config[:entropy_weight] = 0.01  # Help exploration
    elseif objective == SUB_TRAJECTORY_BALANCE
        base_config[:sub_trajectory_length] = 5
    elseif objective == COMBINED_OBJECTIVES
        base_config[:n_iterations] = 1500  # More iterations for complex objective
    end

    return TrainingConfig(; base_config...)
end

"""
    create_fast_config()::TrainingConfig

Create configuration optimized for fast training (development/testing).
"""
function create_fast_config()::TrainingConfig
    return TrainingConfig(
        n_iterations=100,
        batch_size=16,
        learning_rate=1e-2,
        validation_frequency=20
    )
end

"""
    create_robust_config()::TrainingConfig

Create configuration optimized for robust, stable training.
"""
function create_robust_config()::TrainingConfig
    return TrainingConfig(
        n_iterations=2000,
        batch_size=64,
        learning_rate=5e-4,
        entropy_weight=0.001,
        gradient_clip_norm=0.5,
        validation_frequency=50
    )
end

# =============================================================================
# Display Methods
# =============================================================================

function Base.show(io::IO, objective::TrainingObjective)
    objective_names = Dict(
        TRAJECTORY_BALANCE => "Trajectory Balance",
        DETAILED_BALANCE => "Detailed Balance",
        FLOW_MATCHING => "Flow Matching",
        SUB_TRAJECTORY_BALANCE => "Sub-Trajectory Balance",
        DIRECT_FLOW_OBJECTIVE => "Direct Flow Objective",
        COMBINED_OBJECTIVES => "Combined Objectives",
        TRAJECTORY_LIKELIHOOD_MAXIMIZATION => "TLM (ICLR 2025)",
        MULTI_OBJECTIVE_TB => "MOGFN-PC (Gap 5)"
    )
    print(io, get(objective_names, objective, "Unknown Objective"))
end

function Base.show(io::IO, method::PartitionFunctionMethod)
    method_names = Dict(
        SIMPLE_ESTIMATION => "Simple Estimation",
        SAMPLING_ESTIMATION => "Sampling Estimation",
        LEARNABLE_ESTIMATION => "Learnable Parameter",
        ADAPTIVE_ESTIMATION => "Adaptive Estimation"
    )
    print(io, get(method_names, method, "Unknown Method"))
end

function Base.show(io::IO, opt_method::OptimizationMethod)
    print(io, string(opt_method))
end

function Base.show(io::IO, config::TrainingConfig)
    print(io, "TrainingConfig($(config.objective), lr=$(config.learning_rate), batch=$(config.batch_size), iter=$(config.n_iterations), ε=$(config.epsilon))")
end

function Base.show(io::IO, ::MIME"text/plain", config::TrainingConfig)
    # Prints the fields training reads. optimization_method, parameter_regularization and
    # early_stopping_patience are left out on purpose: training reads none of them.
    println(io, "GFlowNet Training Configuration:")
    println(io, "  Objective: $(config.objective)")
    println(io, "  Iterations: $(config.n_iterations)")
    println(io, "  Batch size: $(config.batch_size)")
    println(io, "  Learning rate: $(config.learning_rate)")
    println(io, "  Temperature: $(config.temperature)")
    println(io, "  Epsilon (ε-uniform): $(config.epsilon)$(config.epsilon_decay ? " (annealed)" : "")")
    if config.entropy_weight > 0
        println(io, "  Entropy weight: $(config.entropy_weight)")
    end
    println(io, "  Gradient clipping: $(config.gradient_clip_norm)")
end

function Base.show(io::IO, state::TrainingState)
    elapsed = now() - state.start_time
    print(io, "TrainingState(iter=$(state.iteration), best_loss=$(round(state.best_loss, digits=4)), elapsed=$elapsed)")
end
