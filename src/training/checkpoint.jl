# Checkpoint Versioning for GFlowNet Models
# Handles save/load with zero-pad migration for state dimension changes.
#
# Prerequisite D: Enables training to continue after state_dim changes
# (e.g., adding BRICS labels +16 dims, or MOGFN preferences +64 dims).

using Serialization
using ComponentArrays
using Dates

"""
    ModelCheckpoint

Versioned checkpoint for GFlowNet models. Stores state dimension alongside
parameters so that zero-pad migration can be performed on load.
"""
struct ModelCheckpoint
    version::Int                    # 1=baseline, 2=BRICS, 3=MOGFN, 4=BRICS+MOGFN
    state_dim::Int                  # Actual state dimension when saved
    params::ComponentArray          # Model parameters (forward, backward, log_Z, etc.)
    config::Dict{String,Any}       # Full training config for reproducibility
    metadata::Dict{String,Any}     # Optional: timestamps, metrics, etc.
end

# All supported factories store the first Dense weights on layer_1.
function _checkpoint_layout(params, state_dim, metadata)
    state_dim > 0 || throw(ArgumentError("checkpoint state_dim must be positive"))
    forward_width = size(params.forward.layer_1.weight, 2)
    inferred = forward_width - state_dim
    inferred >= 0 || throw(ArgumentError("state_dim exceeds the saved forward input width"))
    tail = get(metadata, "trailing_block_width", inferred)
    tail isa Integer && tail == inferred ||
        throw(ArgumentError("preference width disagrees with the saved forward input width"))
    if haskey(params, :preference)
        size(params.preference.layer_2.weight, 1) == tail ||
            throw(ArgumentError("preference encoder output width disagrees with the saved layout"))
    elseif tail != 0
        throw(ArgumentError("a model without a preference encoder must have forward input width state_dim"))
    end
    if haskey(params, :backward) && size(params.backward.layer_1.weight, 2) != 2 * state_dim + tail
        throw(ArgumentError("backward input must hold two state blocks and the preference block"))
    end
    if haskey(params, :flow) && size(params.flow.layer_1.weight, 2) != state_dim
        throw(ArgumentError("flow estimator input width disagrees with state_dim"))
    end
    return Int(tail)
end

"""
    save_checkpoint(path::String, model, config::Dict;
                    state_dim::Int, version::Int=1)

Save a versioned checkpoint to disk.

The metadata records `trailing_block_width`, the width of the preference-embedding
block appended AFTER the state-feature block(s) of the first-layer inputs. It is
DERIVED from the saved weights, not restated: the network is the thing that
constrains the layout, and the two layers must stay consistent with whatever the
model was built with. Measured layouts (src/core/interface.jl):

- plain `create_gflownet` / `create_grid_world_gflownet`: forward input is
  exactly `state_dim` wide, backward input exactly `2*state_dim`, trailing width 0;
- preference-conditioned `create_mogfn_gflownet`: forward input is
  `[state_features; preference_embedding]`, backward input is
  `[target_features | source_features | preference_embedding]`, trailing width
  `preference_dim`.

`load_checkpoint` infers this width from the saved layers for older files.
"""
function save_checkpoint(path::String, model, config::Dict;
                         state_dim::Int, version::Int=1)
    trailing_block_width = _checkpoint_layout(model.parameters, state_dim, Dict{String,Any}())

    ckpt = ModelCheckpoint(
        version,
        state_dim,
        model.parameters,
        config,
        Dict{String,Any}(
            "saved_at" => string(now()),
            "n_actions" => length(model.all_actions),
            "trailing_block_width" => trailing_block_width,
        )
    )
    open(path, "w") do io
        serialize(io, ckpt)
    end
    @info "Checkpoint saved" path=path version=version state_dim=state_dim
    return ckpt
end

"""
    load_checkpoint(path::String, target_state_dim::Int)::ModelCheckpoint

Load a checkpoint and zero-pad the first layer weights if the state
dimension has changed.

If `ckpt.state_dim == target_state_dim`, returns the checkpoint as-is.
If `ckpt.state_dim < target_state_dim`, zero-pads the first Dense layer
weights so that new feature dimensions are initialized to zero (no effect
on output until fine-tuned).
If `ckpt.state_dim > target_state_dim`, truncates the main block(s) and keeps
the trailing block.

The migration REBUILDS the parameter ComponentArray around the resized weight,
so `ckpt.params` carries exactly the axes of a model freshly built with
`target_state_dim` (asserted against a fresh model in
test/training/test_checkpoint_migration.jl). The previous implementation
computed the padded matrix and then returned its INPUT unchanged, so a migrated
checkpoint only relabelled `state_dim` and handed back the old parameters --
putting them into a wider model threw a DimensionMismatch on the first forward
pass.

Use `restore_checkpoint!(model, ckpt)` to install the migrated parameters,
synchronise partition functions and set up a fresh optimiser.
"""
function load_checkpoint(path::String, target_state_dim::Int)::ModelCheckpoint
    target_state_dim > 0 || throw(ArgumentError("target_state_dim must be positive"))
    ckpt = open(deserialize, path)
    trailing = _checkpoint_layout(ckpt.params, ckpt.state_dim, ckpt.metadata)

    if ckpt.state_dim == target_state_dim
        @info "Checkpoint loaded (state_dim matches)" path=path
        return ckpt
    end

    if ckpt.state_dim > target_state_dim
        @warn "Checkpoint state_dim ($(ckpt.state_dim)) > target ($target_state_dim). Truncating weights."
    end

    @info "Migrating checkpoint" from_dim=ckpt.state_dim to_dim=target_state_dim

    # Zero-pad forward policy first layer ([state_features])
    new_params = _migrate_params(ckpt.params, :forward, ckpt.state_dim, target_state_dim, trailing)

    # Zero-pad backward policy if present ([target_features | source_features],
    # so its main region is 2 x state_dim wide)
    if haskey(new_params, :backward)
        new_params = _migrate_params(new_params, :backward, 2 * ckpt.state_dim, 2 * target_state_dim, trailing)
    end

    # Zero-pad the flow estimator if present (single [state_features] block; it
    # carries no preference block in any model this package builds).
    if haskey(new_params, :flow)
        new_params = _migrate_params(new_params, :flow, ckpt.state_dim, target_state_dim, 0)
    end

    return ModelCheckpoint(
        ckpt.version,
        target_state_dim,
        new_params,
        ckpt.config,
        merge(ckpt.metadata, Dict{String,Any}(
            "trailing_block_width" => trailing,
            "migrated_from_dim" => ckpt.state_dim,
            "migrated_at" => string(now()),
        ))
    )
end

"""
Zero-pad or truncate the first layer of a sub-component in the parameter
ComponentArray, and REBUILD the array around the resized weight.

`old_input_dim`/`new_input_dim` are the TOTAL main-region widths (state_dim for
`:forward` and `:flow`, 2*state_dim for `:backward`); `trailing_width` is the
preference block appended after the main region, preserved unchanged. The main
region of `:backward` is `[target | source]`, so its two halves are mapped
separately: the source half moves with the block width instead of being cut in
the middle of a fixed layout. With per-block width bw_old = old_input_dim / n
blocks, on growth (new wider):

    forward/flow: old [1:d] -> new [1:d], zeros elsewhere,
                  old trailing -> new [new_d+1 : new_d+t]
    backward:     old [1:bw] -> new [1:bw], old [bw+1 : 2bw] ->
                  new [bw_new+1 : bw_new+bw], old trailing -> new tail

On shrink each block is cut to the first bw_new columns of itself; the trailing
block is always kept whole. Everything not covered by the map stays zero, which
is what makes the migrated network produce IDENTICAL outputs on the old states
(the new columns multiply zero-padded features).

The rebuild goes through `NamedTuple(params)` and the `ComponentArray`
constructor, so the new axes are derived from the new shapes; the test file
asserts they equal the axes of a freshly built model's parameters.
"""
function _migrate_params(params::ComponentArray, component::Symbol,
                         old_input_dim::Int, new_input_dim::Int, trailing_width::Int)
    if !haskey(params, component)
        return params
    end

    comp = params[component]

    # Find the first layer (layer_1 in Lux.Chain)
    haskey(comp, :layer_1) || return params
    haskey(comp.layer_1, :weight) || return params

    old_W = comp.layer_1.weight  # (hidden_dim × old_total)
    old_total = size(old_W, 2)
    new_total = new_input_dim + trailing_width
    new_total == old_total && return params

    # The backward input is two state blocks ([target | source]), not one wide
    # block; old_input_dim/new_input_dim are the TOTAL main widths, so the
    # per-block width is total / number of blocks.
    n_main_blocks = component === :backward ? 2 : 1
    bw_old = old_input_dim ÷ n_main_blocks
    bw_new = new_input_dim ÷ n_main_blocks

    # (new columns, old columns) pairs; uncovered columns are left at zero.
    col_map = Tuple{UnitRange{Int},UnitRange{Int}}[]
    if new_input_dim >= old_input_dim
        # Grow: block i keeps its bw_old columns but sits at the NEW block
        # stride: new [(i-1)*bw_new+1 ...] <- old [(i-1)*bw_old+1 ...]. For
        # backward, this is what moves the source half right of the grown
        # target half instead of overwriting its pad column.
        for i in 1:n_main_blocks
            push!(col_map, (((i-1)*bw_new+1):((i-1)*bw_new+bw_old),
                            ((i-1)*bw_old+1):(i*bw_old)))
        end
    else
        # Shrink: cut each block to the first bw_new columns of itself.
        for i in 1:n_main_blocks
            push!(col_map, (((i-1)*bw_new+1):(i*bw_new),
                            ((i-1)*bw_old+1):((i-1)*bw_old+bw_new)))
        end
    end
    if trailing_width > 0
        # The trailing block keeps its width and moves with the main block(s).
        push!(col_map, (new_input_dim .+ (1:trailing_width),
                        n_main_blocks*bw_old .+ (1:trailing_width)))
    end

    new_W = zeros(eltype(old_W), size(old_W, 1), new_total)
    for (new_cols, old_cols) in col_map
        new_W[:, new_cols] .= old_W[:, old_cols]
    end

    # Rebuild the ComponentArray from the updated NamedTuple: ComponentArrays
    # derives the new axes from the new shapes, so the result matches a freshly
    # built model's parameter axes exactly.
    nt = NamedTuple(params)
    comp_nt = getproperty(nt, component)
    new_comp_nt = merge(comp_nt, (layer_1 = merge(comp_nt.layer_1, (weight = new_W,)),))
    new_nt = merge(nt, NamedTuple{(component,)}((new_comp_nt,)))
    new_params = ComponentArray(new_nt)

    @info "Migrated $(component).layer_1.weight: $(size(old_W)) → $(size(new_W))"
    return new_params
end

"""
    restore_checkpoint!(model, ckpt::ModelCheckpoint; optimizer_rule=model.optimizer.rule)

Install `load_checkpoint`'s parameters in a compatible model and reset its
optimiser using the supplied rule or the destination model's current rule.
Rebuild with the same domain, ordered actions, and ordered initial states as
the writer. The checkpoint stores parameters and layout metadata. Optimiser
moments, RNG state and domain semantics belong to the caller.
"""
function restore_checkpoint!(model::Union{GFlowNetModel,MultiStartGFlowNetModel},
                             ckpt::ModelCheckpoint; optimizer_rule=model.optimizer.rule)
    initial = model isa MultiStartGFlowNetModel ? first(model.initial_states) : model.initial_state
    length(state_to_features(initial)) == ckpt.state_dim ||
        throw(ArgumentError("checkpoint state_dim differs from the destination model"))
    n_actions = get(ckpt.metadata, "n_actions", length(model.all_actions))
    n_actions == length(model.all_actions) ||
        throw(ArgumentError("checkpoint action count differs from the destination model"))
    _checkpoint_layout(ckpt.params, ckpt.state_dim, ckpt.metadata)
    ComponentArrays.getaxes(ckpt.params) == ComponentArrays.getaxes(model.parameters) ||
        throw(ArgumentError("checkpoint parameter names or dimensions differ from the destination model"))

    ps = copy(ckpt.params)
    if model isa MultiStartGFlowNetModel
        ps.log_Z isa AbstractVector && length(ps.log_Z) == length(model.initial_states) ||
            throw(ArgumentError("checkpoint must have one log_Z per initial state"))
        log_z = Vector{Float64}(ps.log_Z)
    else
        log_z = haskey(ps, :log_Z) ? Float64(ps.log_Z) : nothing
    end
    optimizer = Optimisers.setup(optimizer_rule, ps)
    model.parameters = ps
    model.optimizer = optimizer
    if model isa MultiStartGFlowNetModel
        model.log_partition_functions = log_z
    else
        model.log_partition_function = log_z
    end
    return model
end
