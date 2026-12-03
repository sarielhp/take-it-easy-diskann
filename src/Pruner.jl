# An interface for a pruning procedure
module Pruner

export AbsPruner, PrunerAngular
export prune_in, prune_out, prune_w_nbrs
export get_desc, get_R, with_alpha, is_prune_point
export is_prune_required, prune_vertex!

################################################################

using Graphs
using Utils, LoadSave, NNGlobal, NNSearchGraph
using MetricSpace
using DataStructures: PriorityQueue, enqueue!, dequeue!, peek
using GraphSearch
using TimerOutputs

abstract type AbsPruner end

function prune_out(pr::AbsPruner, m::AbsFMS, p::Int, V::Set{Int})
    error("Abstract function prune_out(AbsPruner) is not supposed to be called")
end

get_desc(pr::AbsPruner) = "AbsPruner"
get_R(pr::AbsPruner) = pr.R
with_alpha(pr::AbsPruner, α::Float64) = pr

function is_prune_point(pr::AbsPruner, m::AbsFMS, p::Int, q::Int, r::Int)
    error("is_prune_point not implemented for $(typeof(pr))")
end

function is_prune_required(pr::AbsPruner, m::AbsFMS, G::DiGraph, p::Int)::Bool
    return false
end

"""
    prune_in(pr::AbsPruner, K::NNAbsGraph, p::Int, V::Set{Int})

Computes the pruned neighbor set for `p` given candidate set `V` and existing
outgoing neighbors of `p`.
"""
function prune_in(pr::AbsPruner, K::NNAbsGraph, p::Int, V::Set{Int})
    return prune_w_nbrs(pr, K, p, V)
end

function prune_w_nbrs(pr::AbsPruner, K::NNAbsGraph, p::Int, V::Set{Int})
    N = copy(V)
    for x ∈ outneighbors(K.G, p)
        push!(N, x)
    end
    delete!(N, p)

    return prune_out(pr, K.m, p, N)
end

function prune_vertex!(pr::AbsPruner, K::NNAbsGraph, p::Int, V::Set{Int})
    out = prune_w_nbrs(pr, K, p, V)
    set_out_edges!(K.G, p, out)
end

function prune_array!(pr::AbsPruner, V::Vector{QEntry}, m::AbsFMS, p_base::Int, q::Int)
    for i ∈ length(V):-1:1
        ent = V[i]
        x = ent.vertex
        if (x == q) || is_prune_point(pr, m, p_base, q, x)
            delete_fast!(V, i)
        end
    end
end

function prune_queue!(
    pr::AbsPruner,
    m::AbsFMS,
    p_base::Int,
    v::Int,
    pq::PriorityQueue{Int,Float64},
)
    for xp ∈ pq
        x = xp[1]
        if is_prune_point(pr, m, p_base, v, x)
            delete!(pq, x)
        end
    end
end

#################################################################################
# Angular Pruner
#################################################################################

struct PrunerAngular <: AbsPruner
    R::Int
    R_clean::Int
    L::Int
    f_vanity::Bool
end

PrunerAngular(R::Int, R_clean::Int, L::Int) = PrunerAngular(R, R_clean, L, false)

get_desc(pr::PrunerAngular) = "angle"
is_prune_required(pr::PrunerAngular, m::AbsFMS, G::DiGraph, p::Int)::Bool =
    outdegree(G, p) > pr.R_clean

function prune_angular_list(
    R_max::Int,
    m::AbsFMS,
    p::Int,
    res_in::Vector{Tuple{Int,Float64}},
    f_vanity::Bool = false,
)
    res = [(v, d) for (v, d) ∈ res_in if v != p]
    if isempty(res)
        return Int[]
    end

    # Ensure the closest candidate is first
    i_min = argmin(ent[2] for ent ∈ res)
    res[1], res[i_min] = res[i_min], res[1]

    vanity = Vector{Float64}()
    m_s = SpherePMetric(m, p)
    for ent ∈ res
        push!(m_s, ent[1], ent[2])
        push!(vanity, ent[2])
    end

    k = min(R_max, length(res))
    if f_vanity
        I, _, N = greedy_permutation_vanity(m_s, vanity, k)
    else
        I, _, N = greedy_permutation_naive(m_s, k)
    end

    # Among all points assigned to each angular cluster, choose the closest one to p.
    C = [m_s.I[i] for i ∈ I[1:k]]
    D = [dist(m, p, c) for c ∈ C]
    for i ∈ (k+1):length(N)
        real_id = I[i]
        orig_i = m_s.I[real_id]
        assigned_c = N[i]
        @assert(1 <= assigned_c <= k)

        d_i = dist(m, p, orig_i)
        if d_i < D[assigned_c]
            C[assigned_c] = orig_i
            D[assigned_c] = d_i
        end
    end

    return C
end

function prune_out(pr::PrunerAngular, m::AbsFMS, p::Int, V::Set{Int})
    res = [(v, dist(m, p, v)) for v ∈ V if v != p]
    return Set{Int}(prune_angular_list(pr.R, m, p, res, pr.f_vanity))
end

include("pruners/PDiskAnn.jl")
include("pruners/PBias.jl")
include("pruners/PSetCover.jl")
include("pruners/PHybrid.jl")

end
