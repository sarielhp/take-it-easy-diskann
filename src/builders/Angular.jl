module Angular

export BAngular
export build_graph

###################################################################

using TimerOutputs
using Graphs
using Random
using AlgoParams
using NNGlobal
using Utils
using ..Builders

import DiskAnnBasic
using MetricSpace
using GraphSearch
using NNSearchGraph
using LoadSave
using Pruner


import Cleaner


struct BAngular <: AbsBuilder
    I::Vector{Int}
end

###############################################################################


function clean_angular_inner_vertex(
    env::NEnv,
    params::AlgParams,
    K::NNAbsGraph,
    p,
    f_vanity;
    ws::Union{Nothing,SearchWorkspace} = nothing,
)
    _, _, _, V_v_hop_val, _ =
        find_k_lowest_f_greedy(K.G, K.entry, params.L, j -> dist(K.m, j, p); ws = ws)

    res = [(ent.vertex, ent.dist) for ent ∈ V_v_hop_val]

    out = DiskAnnBasic.robust_prune_angular(env, K, p, res, f_vanity)
    set_out_edges!(K.G, p, out)
    for j ∈ out
        if outdegree(K.G, j) >= params.R_clean
            DiskAnnBasic.angular_prune_vertex!(env, K, j, f_vanity)
        elseif !has_edge(K.G, j, p)
            add_edge!(K.G, j, p)
        end
    end
end

function clean_angular(env::NEnv, params::AlgParams, K::NNAbsGraph; f_vanity = false)
    n = env.n
    π = randperm(n)
    ws = SearchWorkspace(n)

    for i ∈ 1:n
        p = π[i]
        clean_angular_inner_vertex(env, params, K, p, f_vanity; ws = ws)
    end

    for i ∈ 1:n
        p = π[i]
        if outdegree(K.G, p) > params.R
            DiskAnnBasic.angular_prune_vertex!(env, K, p, f_vanity)
        end
    end

    return K
end

function cleaning_ang(env, params::AlgParams, K::NNAbsGraph, clean::Int, _baseD, _desc)
    @assert(nv(K.G) == K.n)
    for i ∈ 1:clean
        K = deepcopy(K)
        set!(K, _baseD * "c" * string(i), _desc * "c" * string(i))
        f_load = load_graph(env, params, K)
        if !f_load
            @timeit env.T K.base_name clean_angular(env, params, K)
            save_graph(env, K)
        end
        push!(env.GG, K)
    end
end

function build_it(env::NEnv, params::AlgParams, base_name::String, n, m_i, I)
    PS = MPointsSpace(m_i, n)
    m = PermutMetric(PS, I)
    K = NNGraph(params, m, n, env.init_graph(n, params.ub_max_degree))

    f_load, H, loaded_I, K.filename, loaded_params = load_graph_permutation(env, params, base_name)

    if f_load
        K.m = PermutMetric(m.m, loaded_I)
        K.G = H
        K.params = loaded_params
        return K
    end
    G, m = K.G, K.m
    ws = SearchWorkspace(n)

    for i ∈ 2:n
        result, _ = find_k_lowest_f(G, K.entry, 6 * params.L, j -> dist(m, i, j); ws = ws)
        out = DiskAnnBasic.prune_angular(env, params, m, i, result, false)

        add_edges!(G, out, i)
        for v ∈ out
            if outdegree(G, v) > 2 * params.R_clean
                DiskAnnBasic.angular_prune_vertex!(env, K, v, false)
            end
        end

        @assert(length(out) > 0)
    end

    save_graph_permutation(env, params, G, m.I, base_name; entry = K.entry)

    return K
end



function Builders.build_graph(
    env::NEnv,
    params::AlgParams,
    info::BAngular,
    m_i::AbstractMatrix,
    base_name::String;
    clean::Int = 2,
)
    printlnf("Building angular greedy graph")
    n = env.n
    @timeit env.T base_name begin
        @timeit env.T "building" begin
            K = build_it(env, params, base_name, n, m_i, info.I)
        end

        set!(K, base_name, base_name)
        push!(env.GG, K)

        cleaning_ang(env, params, K, clean, base_name, base_name)
    end
end



end # module  Angular
