# Smoke test for the scratch copy: load, structural checks, short training of all three
# objectives, refusal checks. Run:
#   julia --project=<scratch copy> smoke.jl

using GFlowNet, Random, Statistics, Printf

println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)

GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
actions = AbstractAction[MoveRight(), MoveUp(), Terminate()]

model = create_multi_start_gflownet([GridState(1, 2, false), GridState(2, 1, false)], actions;
                                    state_dim = 3, hidden_dim = 32)
u = GFlowNet.reachable_union(model)
println("union size (D): ", length(u))
@assert length(u) == 16

model_s = create_multi_start_gflownet([GridState(2, 1, false)], actions;
                                      state_dim = 3, hidden_dim = 32)
A23 = GFlowNet.union_parent_set(model_s, GridState(2, 3, false))
println("A((2,3)) for single start (2,1): ", A23)
@assert A23 == [GridState(2, 2, false)]
us = GFlowNet.reachable_union(model_s)
println("union size (S): ", length(us))
@assert length(us) == 12

m = GFlowNet.backward_measure(model, GridState(3, 3, false))
println("m((3,3,false)) for D = ", m)
@assert abs(m - 1.0) < 1e-10

Random.seed!(7)
for obj in (TRAJECTORY_BALANCE, DETAILED_BALANCE, FLOW_MATCHING),
    ib in (false, true)
    mdl = create_multi_start_gflownet([GridState(1, 2, false), GridState(2, 1, false)], actions;
                                      state_dim = 3, hidden_dim = 32, include_backward = ib)
    cfg = TrainingConfig(objective = obj, n_iterations = 30, batch_size = 8, learning_rate = 0.005)
    h = train_gflownet(mdl, cfg; verbose = false)
    @printf("%s ib=%-5s finite %d/%d  mean loss %.4f\n", string(obj), ib,
            count(isfinite, h.losses), length(h.losses), mean(filter(isfinite, h.losses)))
    flush(stdout)
end

# cyclic refusal
cyclic = [MoveRight(), MoveUp(), MoveLeft(), MoveDown(), Terminate()]
mdl_c = create_multi_start_gflownet([GridState(1, 1, false), GridState(2, 2, false)], cyclic;
                                    state_dim = 3, hidden_dim = 16)
h = train_gflownet(mdl_c, TrainingConfig(objective = TRAJECTORY_BALANCE, n_iterations = 5,
                                         batch_size = 4); verbose = false)
println("TB on cyclic graph: finite ", count(isfinite, h.losses), "/", length(h.losses))
for obj in (DETAILED_BALANCE, FLOW_MATCHING)
    try
        train_gflownet(mdl_c, TrainingConfig(objective = obj, n_iterations = 3, batch_size = 4);
                       verbose = false)
        println("ERROR: $obj did NOT refuse a cyclic graph")
    catch e
        println("$obj refused cyclic graph: ", typeof(e).name.name)
    end
    flush(stdout)
end

# root check
grid11 = create_gflownet(GridState(1, 1, false), actions; state_dim = 3, hidden_dim = 16)
grid22 = create_gflownet(GridState(2, 2, false), actions; state_dim = 3, hidden_dim = 16)
println("check root (1,1): ", GFlowNet.check_root_initial_state(grid11))
println("check root (2,2): ", GFlowNet.check_root_initial_state(grid22))
h = train_gflownet(grid11, TrainingConfig(objective = TRAJECTORY_BALANCE, n_iterations = 3,
                                          batch_size = 4); verbose = false)
println("train root (1,1): finite ", count(isfinite, h.losses), "/", length(h.losses))
try
    train_gflownet(grid22, TrainingConfig(objective = TRAJECTORY_BALANCE, n_iterations = 3,
                                          batch_size = 4); verbose = false)
    println("ERROR: non-root initial state was NOT refused")
catch e
    println("non-root refused: ", e)
end

println("SMOKE OK")
