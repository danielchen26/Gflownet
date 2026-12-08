# Sample forward trajectories from the FULL 50-fragment library with the REAL
# Julia implementation (baseline copy), recording 6-8-fragment non-terminal
# states (smiles, attachment_points, n_fragments) plus a few terminal
# (finalized) molecules, for timing the reverse-cut in Python.
#
# Usage: julia --project=<baseline> julia_sample.jl <out.json> <n_traj> <seed>
using GFlowNet
using JSON3
using Random

include("/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fix_evidence/reaudit/baseline/test/fixtures/molecular.jl")
using .MolecularFixture: RDKIT_AVAILABLE
RDKIT_AVAILABLE || error("RDKit not available")
if !@isdefined(MolState)
    include("/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fix_evidence/reaudit/baseline/src/applications/molecular_generation.jl")
end

out_path = ARGS[1]
n_traj = parse(Int, ARGS[2])
seed = parse(Int, ARGS[3])

function sample_states(n_traj, seed)
    rng = MersenneTwister(seed)
    root = MolState("", Int[], Int[], 0, false, zeros(Float32, FINGERPRINT_DIM))
    nonstarters = FragmentAction[]; starters = FragmentAction[]
    for f in FRAGMENT_LIBRARY
        if f.metadata.is_starter
            push!(starters, f)
        else
            push!(nonstarters, f)
        end
    end
    terminate = TerminateMolAction()

    states = []          # non-terminal states with n_fragments in 6:8
    terminals = String[] # finalized molecules (smiles only)
    traj_lens = Int[]
    n_trapped = 0

    for t in 1:n_traj
        s = root
        s = GFlowNet.apply_action(starters[rand(rng, 1:length(starters))], s)
        depth = 1
        while true
            applicable = FragmentAction[]
            for f in nonstarters
                GFlowNet.is_applicable(f, s) && push!(applicable, f)
            end
            if isempty(applicable)
                n_trapped += 1
                break
            end
            s = GFlowNet.apply_action(applicable[rand(rng, 1:length(applicable))], s)
            depth += 1
            if s.n_fragments in (6, 7, 8)
                key = (s.smiles, tuple(s.attachment_points...), s.n_fragments)
                if !any(x -> x["smiles"] == s.smiles && x["atts"] == s.attachment_points &&
                        x["nf"] == s.n_fragments, states)
                    push!(states, Dict("smiles" => s.smiles,
                                       "atts" => s.attachment_points,
                                       "nf" => s.n_fragments,
                                       "n_heavy" => 0))
                end
            end
            s.n_fragments >= MAX_FRAGMENTS && break
        end
        push!(traj_lens, depth)
        tm = GFlowNet.apply_action(terminate, s)
        push!(terminals, tm.smiles)
    end
    return states, terminals, traj_lens, n_trapped
end

states, terminals, traj_lens, n_trapped = sample_states(n_traj, seed)

# heavy atom counts via RDKit directly
using PythonCall
chem = PythonCall.pyimport("rdkit.Chem")
none = PythonCall.pybuiltins.None
for r in states
    m = chem.MolFromSmiles(r["smiles"])
    r["n_heavy"] = m === none ? -1 : PythonCall.pyconvert(Int, m.GetNumAtoms())
end

uniq_terms = unique(terminals)
payload = Dict(
    "seed" => seed, "n_traj" => n_traj,
    "traj_len_histogram" => Dict(string(k) => count(==(k), traj_lens) for k in unique(traj_lens)),
    "n_trapped_no_attachment" => n_trapped,
    "states" => states,
    "terminals_all" => terminals,
    "terminals_unique" => uniq_terms,
)
open(out_path, "w") do io
    JSON3.write(io, payload)
end
@info "SAMPLED" n_states = length(states) nf_hist = Dict(string(k) => count(r -> r["nf"] == k, states) for k in (6, 7, 8)) mean_depth = sum(traj_lens) / length(traj_lens) unique_terminals = length(uniq_terms)
