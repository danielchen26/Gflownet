# rev2_grid.jl -- review claim: creating a second grid model changes the first one.
using GFlowNet
using Random
println("GFlowNet loaded from $(pkgdir(GFlowNet))")
A = create_grid_world_gflownet(grid_size=3, reward_positions=Dict((3, 3) => 17.0))
s = GridState(3, 3, false)
t = GridState(3, 3, true)
report(label) = println(label, ": reward(3,3 terminal) = ", GFlowNet.reward(t),
    " | MoveRight applicable at (3,3) = ", GFlowNet.is_applicable(MoveRight(), s),
    " | features(3,3) = ", round.(GFlowNet.state_to_features(s), digits=3))
draw(m, n=2000) = begin
    Random.seed!(1)
    terms = [GFlowNet.sample_trajectory(m).states[end] for _ in 1:n]
    (n=length(unique(terms)), maxx=maximum(x.x for x in terms), beyond=count(x -> x.x > 3 || x.y > 3, terms))
end
report("1. after creating A (3x3, reward 17 at (3,3))")
println("   2000 draws from A: distinct terminals = ", (d = draw(A); d.n), ", largest x = ", d.maxx, ", terminals outside the 3x3 grid = ", d.beyond)
B = create_grid_world_gflownet(grid_size=5, reward_positions=Dict((3, 3) => 2.0, (5, 5) => 50.0))
report("2. after creating B (5x5, rewards (3,3)=>2, (5,5)=>50); A itself was not touched")
println("   the same seeded 2000 draws from A: distinct terminals = ", (d = draw(A); d.n), ", largest x = ", d.maxx, ", terminals outside the 3x3 grid = ", d.beyond)
println("DONE")
