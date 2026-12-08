# Ground-truth enumeration with the REAL Julia implementation, replicating
# enumerate_fragment_dag from test/applications/molecular/test_fragment_dag_is_tree.jl
# verbatim, plus identity-(a) parent sets and raw reps per canonical node.
#
# Usage: julia --project=<baseline> julia_enum.jl <molgen_file> <out.json> <maxfrag> <id>...
using GFlowNet
using JSON3

include("/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fix_evidence/reaudit/baseline/test/fixtures/molecular.jl")
using .MolecularFixture: RDKIT_AVAILABLE
@info "RDKIT_AVAILABLE = $RDKIT_AVAILABLE" reason = MolecularFixture.rdkit_reason()
RDKIT_AVAILABLE || error("RDKit not available")

const MOLGEN = ARGS[1]
const OUTPATH = ARGS[2]
const MAXFRAG = parse(Int, ARGS[3])
const IDS = parse.(Int, ARGS[4:end])

if !@isdefined(MolState)
    include(MOLGEN)
end

# ---- canonical_key and enumerate_fragment_dag: VERBATIM from the test file ----
function canonical_key(state::MolState)
    c = RDKitBridge.canonicalize_smiles(state.smiles)
    return (c === nothing ? state.smiles : c, state.is_terminated)
end

function enumerate_fragment_dag(all_actions)
    npaths    = Dict{Tuple{String,Bool}, Int}()
    parents   = Dict{Tuple{String,Bool}, Set{Tuple{String,Bool}}}()
    rewards   = Dict{Tuple{String,Bool}, Float64}()
    sequences = Dict{Tuple{String,Bool}, Vector{Vector{Int}}}()
    # --- spike additions (do not touch the walk itself) ---
    ident_parents = Dict{Tuple{String,Bool,Vector{Int},Vector{Int}},
                          Set{Tuple{String,Bool,Vector{Int},Vector{Int}}}}()
    reps          = Dict{Tuple{String,Bool}, Set{Tuple{String,Bool,Vector{Int},Vector{Int}}}}()
    defect_edges  = Ref(0)

    root = MolState("", Int[], Int[], 0, false, zeros(Float32, FINGERPRINT_DIM))

    function walk!(state, sequence)
        key = canonical_key(state)
        for (i, action) in enumerate(all_actions)
            GFlowNet.is_applicable(action, state) || continue
            child = try
                GFlowNet.apply_action(action, state)
            catch
                nothing
            end
            child === nothing && continue
            child == state && continue

            if !(action isa TerminateMolAction) &&
               child.smiles == state.smiles && child.is_terminated == state.is_terminated &&
               isempty(child.attachment_points) && !isempty(state.attachment_points)
                defect_edges[] += 1
            end

            child_key = canonical_key(child)
            npaths[child_key] = get(npaths, child_key, 0) + 1
            push!(get!(parents, child_key, Set{Tuple{String,Bool}}()), key)
            witnesses = get!(sequences, child_key, Vector{Int}[])
            length(witnesses) < 4 && push!(witnesses, vcat(sequence, i))

            ident_key   = (state.smiles, state.is_terminated,
                           state.attachment_points, state.attachment_labels)
            child_ident = (child.smiles, child.is_terminated,
                           child.attachment_points, child.attachment_labels)
            push!(get!(ident_parents, child_ident,
                       Set{Tuple{String,Bool,Vector{Int},Vector{Int}}}()), ident_key)
            push!(get!(reps, child_key,
                       Set{Tuple{String,Bool,Vector{Int},Vector{Int}}}()), child_ident)
            push!(get!(reps, key,
                       Set{Tuple{String,Bool,Vector{Int},Vector{Int}}}()), ident_key)

            if child.is_terminated
                rewards[child_key] = GFlowNet.reward(child)
            else
                push!(sequence, i)
                walk!(child, sequence)
                pop!(sequence)
            end
        end
    end
    walk!(root, Int[])

    return (; npaths, parents, rewards, sequences, root_key = canonical_key(root),
            ident_parents, reps, defect_edges)
end

ids = IDS
fragments = FragmentAction[FRAGMENT_LIBRARY[i] for i in ids]
all_actions = AbstractAction[fragments..., TerminateMolAction()]
@info "Instance: ids=$(ids)  max_fragments_check=$(MAXFRAG)  n_actions=$(length(all_actions))"

dag = enumerate_fragment_dag(all_actions)

keystr(k) = JSON3.write([k[1], k[2]])
identstr(k) = JSON3.write(Dict("smiles" => k[1], "terminated" => k[2],
                               "attachments" => k[3], "labels" => k[4]))

canon = Dict{String,Any}()
for (k, ps) in dag.parents
    canon[keystr(k)] = Dict(
        "parents"  => [keystr(p) for p in sort(collect(ps))],
        "npaths"   => dag.npaths[k],
        "reps"     => [identstr(r) for r in dag.reps[k]],
    )
end
ident = Dict{String,Any}()
for (k, ps) in dag.ident_parents
    ident[identstr(k)] = Dict("parents" => [identstr(p) for p in ps])
end

term_paths = Dict{Int,Int}()
for (k, v) in dag.npaths
    k[2] || continue
    # count trajectories ENDING here: children that are terminal contribute one
    # walk edge each; the test measures npaths at terminals == trajectory count
end
out = Dict(
    "fragment_ids" => ids,
    "max_fragments" => MAXFRAG,
    "n_canonical_nodes" => length(dag.npaths),
    "n_terminal_canonical" => count(k -> k[2], keys(dag.npaths)),
    "n_nonterminal_canonical" => count(k -> !k[2], keys(dag.npaths)),
    "defect_edges" => dag.defect_edges[],
    "canonical" => canon,
    "ident_a" => ident,
)
open(OUTPATH, "w") do io
    JSON3.write(io, out)
end
indeg = Dict{Int,Int}()
for ps in values(dag.parents)
    n = length(ps)
    indeg[n] = get(indeg, n, 0) + 1
end
@info "DONE" n_nodes = length(dag.npaths) terminal = out["n_terminal_canonical"] indegree = indeg defect_edges = dag.defect_edges[]
