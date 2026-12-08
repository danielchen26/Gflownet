using GFlowNet
cells = [(x, y) for x in 1:3 for y in 1:3]
app = [c for c in cells if GFlowNet.is_applicable(Terminate(), GridState(c..., false))]
println("cells where Terminate is applicable: ", length(app), " of 9; not applicable at: ", setdiff(cells, app))
