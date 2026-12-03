#### Pruner implementing DiskAnn (Vamana) RobustPrune

module PDiskAnn

export PrunerDA
export disk_ann_prune_out

using Graphs
using Utils, LoadSave, NNGlobal, NNSearchGraph
using MetricSpace
using DataStructures: PriorityQueue, enqueue!, dequeue!, peek
using GraphSearch
using TimerOutputs
using ..Pruner

struct PrunerDA <: AbsPruner
    α::Float64
    R::Int
    R_clean::Int
    L::Int
end

function Pruner.is_prune_point(pr::PrunerDA, m::AbsFMS, p_base::Int, q::Int, r::Int)
    return pr.α * dist(m, q, r) <= dist(m, p_base, r)
end

Pruner.get_desc(pr::PrunerDA) = "da"
Pruner.with_alpha(pr::PrunerDA, α::Float64) = PrunerDA(α, pr.R, pr.R_clean, pr.L)

function Pruner.is_prune_required(pr::PrunerDA, _m::AbsFMS, G::DiGraph, p::Int)::Bool
    return outdegree(G, p) > pr.R_clean
end

"""
    disk_ann_prune_out(α, R, m::AbsFMS, p::Int, V::Set{Int})

Vamana/DiskANN RobustPrune: iteratively selects the closest remaining candidate
`v` to `p` and prunes all `x` in its Apollonius ball `α * dist(v, x) <= dist(p, x)`.
"""
function disk_ann_prune_out(α::Real, R::Int, m::AbsFMS, p::Int, V::Set{Int})
    pq = PriorityQueue{Int,Float64}()

    for o ∈ V
        if o != p
            enqueue!(pq, o, dist(m, p, o))
        end
    end

    out = Set{Int}()
    while !isempty(pq)
        v, _ = peek(pq)
        dequeue!(pq)
        push!(out, v)
        if length(out) >= R
            break
        end
        for xp ∈ pq
            x = xp[1]
            if α * dist(m, v, x) <= dist(m, p, x)
                delete!(pq, x)
            end
        end
    end

    return out
end

function Pruner.prune_out(pr::PrunerDA, m::AbsFMS, p::Int, V::Set{Int})
    return disk_ann_prune_out(pr.α, pr.R, m, p, V)
end

end
