# Core DiskANN / Vamana pruning and cleaning primitives.
module DiskAnnBasic

using Graphs
using DataStructures
using TimerOutputs
using Random

using MetricSpace
using GraphSearch
using NNSearchGraph
using NNGlobal
using AlgoParams
using Pruner
using Pruner.PDiskAnn: disk_ann_prune_out
using Format
using Utils

"""
    robust_prune_only(m::AbsFMS, p::Int, V::Set{Int}, α::Float64, R::Int)

Delegates to `PDiskAnn.disk_ann_prune_out`.
"""
function robust_prune_only(m::AbsFMS, p::Int, V::Set{Int}, α::Float64, R::Int)
    return disk_ann_prune_out(α, R, m, p, V)
end

"""
    robust_prune(K::NNAbsGraph, p::Int, V::Set{Int}; α = K.params.α)

Runs RobustPrune on `V ∪ outneighbors(K.G, p)` for vertex `p`.
"""
function robust_prune(K::NNAbsGraph, p::Int, V::Set{Int}; α::Float64 = K.params.α)
    N = copy(V)
    for x ∈ outneighbors(K.G, p)
        push!(N, x)
    end
    delete!(N, p)

    return disk_ann_prune_out(α, K.params.R, K.m, p, N)
end

function robust_prune_array!(V::Vector{QEntry}, m::AbsFMS, p::Int, t::Int, α::Float64)
    for i ∈ length(V):-1:1
        ent = V[i]
        x = ent.vertex
        if (x == t) || (α * dist(m, t, x) <= dist(m, p, x))
            delete_fast!(V, i)
        end
    end
end

function robust_prune_vertex!(K::NNAbsGraph, p::Int, V::Set{Int}; α::Float64 = K.params.α)
    out = robust_prune(K, p, V; α = α)
    set_out_edges!(K.G, p, out)
end

function robust_prune_vertex_w_nbrs!(env::NEnv, K::NNAbsGraph, v; α::Float64 = K.params.α)
    U = Set{Int}(outneighbors(K.G, v))
    robust_prune_vertex!(K, v, U; α = α)
end

function clean(
    env::NEnv,
    K::NNAbsGraph;
    α::Float64 = K.params.α,
    f_update_out::Bool = true,
    ws::Union{Nothing,SearchWorkspace} = nothing,
)
    n, L = K.params.n, K.params.L
    π = randperm(n)
    ws_local = ws === nothing ? SearchWorkspace(n) : ws

    rpv::Int = 0
    for i ∈ 1:n
        p = π[i]
        _, cost, V, _, _ =
            find_k_lowest_f_greedy(K.G, K.entry, L, j -> dist(K.m, j, p); ws = ws_local)

        if (i & 0x3fff) == 0
            printlnf(
                "    clean cost: ",
                cost,
                " size V: ",
                length(V),
                " i: ",
                i,
                "/",
                format(n, commas = true),
                "  rpv: ",
                rpv,
            )
        end

        out = robust_prune(K, p, V; α = α)
        if f_update_out
            set_out_edges!(K.G, p, out)
        end
        for j ∈ out
            if outdegree(K.G, j) >= K.params.R_clean
                U = Set{Int}(outneighbors(K.G, j))
                push!(U, p)
                robust_prune_vertex!(K, j, U; α = α)
                rpv += 1
            elseif !has_edge(K.G, j, p)
                add_edge!(K.G, j, p)
                @assert(outdegree(K.G, j) <= K.params.ub_max_degree)
            end
        end
    end

    # Cap any vertices that grew slightly above R during reverse-edge additions.
    for i ∈ 1:n
        p = π[i]
        if outdegree(K.G, p) > K.params.R
            robust_prune_vertex!(K, p, Set{Int}(); α = α)
        end
    end

    return K
end

function prune_angular(
    env::NEnv,
    params::AlgParams,
    m,
    p::Int,
    res::Vector{Tuple{Int,Float64}},
    f_vanity::Bool,
)
    return Pruner.prune_angular_list(params.R, m, p, res, f_vanity)
end

function robust_prune_angular(
    env::NEnv,
    K,
    p::Int,
    res::Vector{Tuple{Int,Float64}},
    f_vanity::Bool,
)
    U = [(v, dist(K.m, p, v)) for v ∈ outneighbors(K.G, p)]
    for ent ∈ res
        push!(U, (ent[1], ent[2]))
    end

    return prune_angular(env, K.params, K.m, p, U, f_vanity)
end

function angular_prune_vertex!(env::NEnv, K::NNAbsGraph, p, f_vanity)
    m = K.m
    U = [(v, dist(m, p, v)) for v ∈ outneighbors(K.G, p)]

    out = prune_angular(env, K.params, m, p, U, f_vanity)
    set_out_edges!(K.G, p, out)

    return out
end

export clean, robust_prune, robust_prune_only
export robust_prune_array!, robust_prune_vertex!, robust_prune_vertex_w_nbrs!
export robust_prune_angular, prune_angular, angular_prune_vertex!

end
