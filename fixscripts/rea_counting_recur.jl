# Standalone check of the backward-measure recursion of rea_counting_leak.jl (no package).
module RecurCheck
struct St
    count::Int
    is_terminal::Bool
end
Base.:(==)(a::St, b::St) = a.count == b.count && a.is_terminal == b.is_terminal
Base.hash(s::St, h::UInt) = hash((s.count, s.is_terminal), h)
const INC = [1, 2, 5, 10]
const S0 = St(0, false)
step_state(c, i) = St(c + i, 40 <= c + i <= 60)

function reachable()
    seen = Set{St}()
    order = St[]
    queue = St[S0]
    while !isempty(queue)
        s = popfirst!(queue)
        s in seen && continue
        push!(seen, s)
        push!(order, s)
        for i in INC
            s.is_terminal && continue
            c = step_state(s.count, i)
            c in seen || push!(queue, c)
        end
    end
    return order, seen
end
const ORDER, SEEN = reachable()
println("states ", length(ORDER), "; first 30: ",
        join((string(s.count, s.is_terminal ? "t" : "") for s in ORDER[1:min(30, end)]), " "))

"Parents of `s` among the reached states, by is_applicable / apply_action alone."
function fwd_parents(s)
    out = St[]
    for p in ORDER
        p.is_terminal && continue
        for i in INC
            if p.count + i <= 100 && step_state(p.count, i) == s
                p in out || push!(out, p)
                break
            end
        end
    end
    return out
end
B = Dict{St,Float64}(S0 => 1.0)
for s in ORDER
    s == S0 && continue
    ps = fwd_parents(s)
    B[s] = sum(get(B, p, 0.0) for p in ps; init = 0.0)
end
for c in (1, 2, 5, 10, 20, 30, 35, 38, 39)
    println("B($c, false) = ", round(B[St(c, false)]; sigdigits = 6), "  parents ",
            join((string(p.count) for p in fwd_parents(St(c, false))), ","))
end
for c in 40:49
    println("B($c, true) = ", round(B[St(c, true)]; sigdigits = 6), "  parents ",
            join((string(p.count) for p in fwd_parents(St(c, true))), ","))
end
end
