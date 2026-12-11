const STANDARD_MOLECULAR_OBJECTIVES = ("qed", "sa_norm", "logp_score", "mw_score")
const PREFERENCE_ALIASES = Dict("sa" => "sa_norm", "logp" => "logp_score", "mw" => "mw_score")

"""Resolve preference IDs (including the original four-slider aliases) in model input order."""
function pareto_weights(preferences, names)
    preferences isa AbstractDict || throw(ArgumentError("preferences must be an object"))
    weights = zeros(length(names))
    seen = Set{Int}()
    for (key, value) in pairs(preferences)
        id = lowercase(String(key))
        index = findfirst(name -> lowercase(name) == id, names)
        if isnothing(index)
            index = findfirst(==(get(PREFERENCE_ALIASES, id, "")), names)
        end
        isnothing(index) && throw(ArgumentError("Unknown preference '$key'. Objectives: $(join(names, ", "))"))
        index in seen && throw(ArgumentError("Duplicate preference for $(names[index])"))
        value isa Real && !(value isa Bool) && isfinite(value) && value >= 0 ||
            throw(ArgumentError("Preference weights must be finite, nonnegative numbers"))
        push!(seen, index)
        weights[index] = value
    end
    total = sum(weights)
    isfinite(total) && total > 0 || throw(ArgumentError("Preference weights must have a positive finite sum"))
    return weights ./ total
end

"""Mark nondominated points in the full objective space; project hypervolume onto the first two axes."""
function pareto_summary!(points, names)
    scores = [[p["objectives"][id] for id in names] for p in points]
    for (i, score) in enumerate(scores)
        points[i]["is_pareto_optimal"] = !any(scores) do other
            all(other .>= score) && any(other .> score)
        end
    end
    ranges = Dict(name => collect(extrema(p["objectives"][name] for p in points))
                  for name in names if !isempty(points))
    axes = names[1:min(2, length(names))]
    hv = if length(axes) == 2
        area, ymax = 0.0, 0.0
        for v in sort(scores; by=first, rev=true)
            # Sweep from right to left. Each newly covered band is disjoint.
            y = max(0.0, v[2])
            area += max(0.0, v[1]) * max(0.0, y - ymax)
            ymax = max(ymax, y)
        end
        area
    elseif length(axes) == 1
        maximum((max(0.0, only(v)) for v in scores); init=0.0)
    else
        nothing
    end
    return Dict{String,Any}("points" => points, "objective_names" => names, "objective_ranges" => ranges,
                            "hypervolume" => hv, "hypervolume_axes" => axes,
                            "hypervolume_reference" => zeros(length(axes)))
end
