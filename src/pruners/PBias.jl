module PBias

export PrunerBias

using Graphs
using Utils, LoadSave, NNGlobal, NNSearchGraph
using MetricSpace
using DataStructures: PriorityQueue, enqueue!, dequeue!, peek
using GraphSearch
using TimerOutputs
using ..Pruner
using ..Pruner.PDiskAnn

struct PrunerBias <: AbsPruner
    src::Int
    α::Float64
    R::Int
    R_clean::Int
    L::Int
    mode::Symbol
end

PrunerBias(src::Int, α::Float64, R::Int, R_clean::Int, L::Int) =
    PrunerBias(src, α, R, R_clean, L, :sum)

function Pruner.is_prune_point(pr::PrunerBias, m::AbsFMS, p_base::Int, q::Int, r::Int)
    return pr.α * dist(m, q, r) <= dist(m, p_base, r)
end

Pruner.get_desc(pr::PrunerBias) = "BiasP"
Pruner.with_alpha(pr::PrunerBias, α::Float64) =
    PrunerBias(pr.src, α, pr.R, pr.R_clean, pr.L, pr.mode)

function Pruner.is_prune_required(pr::PrunerBias, _m::AbsFMS, G::DiGraph, p::Int)::Bool
    return outdegree(G, p) > pr.R_clean
end

function prune_score(m::AbsFMS, s::Int, p::Int, o::Int)
    ℓ_p_o = dist(m, p, o)
    ℓ_s_o = dist(m, s, o)

    if ℓ_s_o == 0.0
        return -1.0
    end

    return ℓ_p_o / ℓ_s_o
end

function Pruner.prune_out(pr::PrunerBias, m::AbsFMS, p::Int, V::Set{Int})
    return disk_ann_prune_out(pr.α, pr.R, m, p, V)
end

function Pruner.prune_in(pr::PrunerBias, K::NNAbsGraph, p::Int, V::Set{Int})
    N = copy(V)
    for x ∈ outneighbors(K.G, p)
        push!(N, x)
    end
    delete!(N, p)

    src = pr.src > 0 ? pr.src : K.entry
    pq = PriorityQueue{Int,Float64}()
    for o ∈ N
        key = if pr.mode == :ratio
            prune_score(K.m, src, p, o)
        else
            dist(K.m, src, o) + dist(K.m, p, o)
        end
        enqueue!(pq, o, key)
    end

    out = Set{Int}()
    while !isempty(pq)
        v, _ = peek(pq)
        dequeue!(pq)
        push!(out, v)
        if length(out) >= pr.R
            break
        end
        Pruner.prune_queue!(pr, K.m, p, v, pq)
    end

    return out
end

end
