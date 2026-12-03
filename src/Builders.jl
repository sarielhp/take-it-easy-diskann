"""
    Builders

This module provides various graph building algorithms for Nearest Neighbor Search.
It defines an abstract type `AbsBuilder` and concrete implementations for different strategies
like Voronoi, Greedy Naive, Greedy Splitter, and DiskAnn. It also includes utility functions
for managing priority queues, updating metrics, and cleaning graphs.
"""
module Builders

export AbsBuilder
export cleaning
export queue_points
export build_graph

# Utilities for helping implementing builders...
export update_metric_queue_and_radii
export queue_get_next
export nn_add_edges!
export nn_add_edges_hop!
#export  robust_prune_hop!

export add_edge_and_prune!, add_edges_and_prune!

#export  nn_distance  # Return the nearest-neighbor distance to the query point

######################################################################

import DiskAnnBasic
using TimerOutputs
using Graphs
using DataStructures
using MetricSpace
using LoadSave
using NNGlobal
using NNSearchGraph
using Utils
using GraphSearch
using Cleaner
using AlgoParams

abstract type AbsBuilder end

"""
    build_graph( env::NEnv, params::AlgParams, nnc::AbsBuilder,
                       m_i::MetricSpace.AbsFMS, n::Int, 
                       base_name::String )
TBW
"""
function build_graph(
    env::NEnv,
    params::AlgParams,
    nnc::AbsBuilder,
    m_i::AbstractMatrix,
    base_name::String;
    clean::Int = 2,
)
    error("Builders.build_graph(::NEnv, ::$(typeof(nnc)), ...): Not implemented")
end


include("builders/GreedyNaive.jl")
using .GreedyNaive

include("builders/GreedyGraphInc.jl")
using .GreedyGraphInc

include("builders/DiskAnn.jl")
using .DiskAnn

include("builders/DiskAnnExt.jl")
using .DiskAnnExt

include("builders/Angular.jl")
using .Angular

include("builders/SelfFixInc.jl")
using .SelfFixInc

include("builders/IncGraph.jl")
using .IncGraph

###############################################################

function queue_points(m, n)
    R = fill(-1.0, n)
    qadii = PriorityQueue{Int,Float64}(Base.Reverse)
    for i ∈ 2:n
        R[i] = dist(m, 1, i)  # i == π[ i ] so redundant to use π 
        enqueue!(qadii, i, R[i])
    end
    R[1] = maximum(R[2:n])

    return qadii, R
end


function queue_get_next(env, K, qadii; ws::Union{Nothing,SearchWorkspace} = nothing)
    @assert(!isempty(qadii))
    while true
        curr, r_curr = peek(qadii)
        new_rad = nn_distance(env, K, curr; ws = ws)
        if new_rad < 0.99 * r_curr
            qadii[curr] = r_curr = new_rad
            ncurr, _ = peek(qadii)
            if ncurr != curr
                continue
            end
        end
        return curr, r_curr
    end
end

###########################################################################3


function update_metric_queue_and_radii(m, qadii, R, i, curr, r_curr)
    # Okay, the point curr is the next point in the greedy permutation...
    swap!(m, i, curr)

    # A bit of shenanigan with the queue
    r_i = qadii[i]
    qadii[curr] = r_i
    dequeue!(qadii, i)
    R[i] = r_curr
end

#############################################################################

function add_edge_and_prune!(env::NEnv, K::NNAbsGraph, u::Int, v::Int)
    if has_edge(K.G, u, v)
        return
    end

    if outdegree(K.G, u) > K.params.R_clean
        DiskAnnBasic.robust_prune_vertex_w_nbrs!(env, K, u)
    end

    @assert(outdegree(K.G, u) < K.params.ub_max_degree)

    add_edge!(K.G, u, v)
end


function add_edges_and_prune!(env::NEnv, K::NNAbsGraph, srcs, v, f_monotone = false)
    for s ∈ srcs
        if !f_monotone || (s < v)
            add_edge_and_prune!(env, K, s, v)
        end
    end
end


function nn_add_edges!(
    env::NEnv,
    params::AlgParams,
    G::DiGraph{Int},
    m,
    i::Int,
    r_i::Float64,
    factor::Float64;
    entry::Int = 1,
    ws::Union{Nothing,SearchWorkspace} = nothing,
)
    out = Vector{Int}()
    result, _ = find_k_lowest_f_greedy(G, entry, params.L, j -> dist(m, i, j); ws = ws)
    forced::Int = 1
    for ent ∈ result
        u = ent.vertex
        dista = ent.dist
        if (dista < factor * r_i) || (forced > 0)
            forced -= 1
            if outdegree(G, u) < params.ub_max_degree
                add_edge!(G, u, i)
                push!(out, u)
            end
        end
    end

    return out
end

function nn_add_edges_hop!(
    env::NEnv,
    K::NNAbsGraph,
    m,
    i,
    r_i,
    factor,
    f_path_all = false,
    f_monotone = false;
    ws::Union{Nothing,SearchWorkspace} = nothing,
)
    _, _, _, hops, path =
        find_k_lowest_f_greedy(K.G, K.entry, K.params.L, j -> dist(m, i, j); f_path = true, ws = ws)

    r_min = minimum(t.dist for t ∈ hops)
    r_max = max(r_i, r_min) * factor

    hops_f = filter(t -> (t.dist <= r_max), hops)

    out = robust_prune_hop!(
        env,
        K.params,
        m,
        i,
        hops_f;
        f_random = false,
        max_len = K.params.R,
    )

    add_edges_and_prune!(env, K, out, i, f_monotone)

    if f_path_all
        add_edges_and_prune!(env, K, [first(x) for x ∈ path], i, f_monotone)
    end

    return out
end

function cleaning(env, K::NNAbsGraph, clean::Int, _baseD, _desc)
    @assert(nv(K.G) == K.n)

    for i ∈ 1:clean
        K = deepcopy(K)
        set!(K, _baseD * "c" * string(i), _desc * "c" * string(i))
        α_pass = (clean >= 2 && i == 1) ? K.params.α_init : K.params.α
        f_load = load_graph(env, K.params, K)
        if !f_load
            printlnf("   ", K.base_name, " :  Cleaning (α=", α_pass, ")...")
            @timeit env.T K.base_name DiskAnnBasic.clean(env, K; α = α_pass)

            save_graph(env, K)
        end
        if i == clean
            push!(env.GG, K)
        end
    end
end


end # Builders module
