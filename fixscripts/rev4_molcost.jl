# rev4_molcost.jl -- cost of the package's own training iteration in the fragment domain, on the tree this
# script is run with (d1f64f4d in fix_evidence/review2/copy; the candidate tree 1075bad2 in
# gpt_snapshot/candidate_run).  No probing of my own: sample_trajectory and train_step! exactly as
# train_gflownet calls them, timed separately, in blocks of ten iterations.
#
#   julia --project=<tree> rev4_molcost.jl <8|full> <iterations> <batch>
using GFlowNet, Random, Statistics, Dates
println("GFlowNet loaded from $(pathof(GFlowNet))")
root_pkg = pkgdir(GFlowNet)
include(joinpath(root_pkg, "src", "utils", "visualization", "python", "rdkit_bridge.jl"))
using .RDKitBridge
RDKitBridge.init_rdkit!()
include(joinpath(root_pkg, "src", "applications", "molecular_generation.jl"))

const X8 = [1, 2, 5, 41, 42, 43, 44, 45]
r4(x) = round(x; sigdigits = 4)

function main(which, iters, batch)
    ids = which == "8" ? X8 : (1:length(FRAGMENT_LIBRARY))
    Random.seed!(1)
    lib = FragmentAction[FRAGMENT_LIBRARY[i] for i in ids]
    model = create_molecular_gflownet(fragment_library = lib)
    config = GFlowNet.TrainingConfig(n_iterations = iters, batch_size = batch, epsilon_decay = false)
    sconf = GFlowNet.SamplingConfig(strategy = GFlowNet.STOCHASTIC_SAMPLING, temperature = 1.0,
                                    epsilon = config.epsilon, max_trajectory_length = 100)
    println("START $(now())  library: $(which) ($(length(lib)) fragments + Terminate), batch $batch, $iters iterations, objective $(config.objective), lr $(config.learning_rate), epsilon $(config.epsilon), parent mode $(parent_enumeration_mode(model))")
    seen = Set{MolState}()
    t_sample = zeros(iters); t_step = zeros(iters); losses = zeros(iters); n_new = zeros(Int, iters); n_states = zeros(Int, iters)
    for it in 1:iters
        t0 = time()
        trajs = [GFlowNet.sample_trajectory(model; config = sconf) for _ in 1:batch]
        t_sample[it] = time() - t0
        for tr in trajs, s in tr.states
            if !(s in seen)
                push!(seen, s)
                n_new[it] += 1
            end
            n_states[it] += 1
        end
        t1 = time()
        loss, _ = GFlowNet.train_step!(model, trajs, config)
        t_step[it] = time() - t1
        losses[it] = loss
    end
    println("distinct states visited: $(length(seen)); states per iteration (mean) $(r4(mean(n_states)))")
    for k in 1:10:iters
        rng = k:min(k + 9, iters)
        println("  iterations $(lpad(k, 4))-$(lpad(rng[end], 4)): sample $(r4(mean(t_sample[rng]))) s   train_step! $(r4(mean(t_step[rng]))) s   per iteration $(r4(mean(t_sample[rng] + t_step[rng]))) s   new states per iteration $(r4(mean(n_new[rng])))   loss $(r4(losses[rng[1]])) -> $(r4(losses[rng[end]]))")
    end
    println("END $(now())")
end

main(ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]))
