"""
    GreedyGraphInc

    Build a greedy graph using the greedy permutation. Uses the graph
    built so far to find the neighbors to connect to.
"""

module GreedyGraphInc

export BGreedyGraphInc
export build_graph

###################################################################

using TimerOutputs
using Graphs
using Random

using NNGlobal
using AlgoParams
using Utils
using ..Builders

import DiskAnnBasic
using MetricSpace
using GraphSearch
using NNSearchGraph
using LoadSave
using Pruner


import Cleaner


struct BGreedyGraphInc <: AbsBuilder
    I::Vector{Int}          # Greedy permutation
    D::Vector{Float64}      # Associated radii
    bFactor::Float64
end

function nng_greedy_dag!(
    env::NEnv,
    params::AlgParams,
    base_name,
    K::NNAbsGraph,
    R::Vector{Float64},
    n::Int,
    factor::Float64 = 1.1,
)

    printlnf("nng_greedy_dag! start")
    G, m = K.G, K.m

    f_load, H, I, _, K.filename, loaded_params =
        load_graph_permutation_radii(env, params, base_name)
    if f_load
        K.m = PermutMetric(m.m, I)
        K.G = H
        K.params = loaded_params
        return
    end

    ws = SearchWorkspace(n)
    @assert(length(R) == n, "R must have the same length.")
    for i ∈ 2:n
        result, _ = find_k_lowest_f(G, K.entry, 2 * params.L, j -> dist(m, i, j); ws = ws)

        r_min = minimum(x[2] for x ∈ result)
        r_max = r_min * factor

        V = Set{Int}(x[1] for x ∈ result if x[2] <= r_max)
        out = DiskAnnBasic.robust_prune_only(m, i, V, params.α, round(Int, params.R))
        if isempty(out) && !isempty(result)
            push!(out, result[1][1])
        end

        add_edges!(G, out, i)
    end

    save_graph_permutation_radii(env, params, G, m.I, R, base_name; entry = K.entry)
end


function nng_greedy_graph(
    env::NEnv,
    params::AlgParams,
    base_name::String,
    n,
    m_i,
    I,
    D,
    factor::Float64,
)
    printlnf("function  nng_greedy_graph")

    PS = MPointsSpace(m_i, n)
    m = PermutMetric(PS, I)
    K = NNGraph(params, m, n, env.init_graph(n, params.ub_max_degree))

    nng_greedy_dag!(env, params, base_name, K, D, n, factor)
    return K
end



function Builders.build_graph(
    env::NEnv,
    params::AlgParams,
    info::BGreedyGraphInc,
    m_i::AbstractMatrix,
    base_name::String;
    clean::Int = 2,
)
    base_name = base_name * num2str_u(info.bFactor)

    printlnf("Building greedy graph ", info.bFactor)
    n = env.n
    @timeit env.T base_name begin
        @timeit env.T "building" begin
            K = nng_greedy_graph(
                env,
                params,
                base_name,
                n,
                m_i,
                info.I,
                info.D,
                info.bFactor,
            )
        end

        set!(K, base_name, base_name)
        push!(env.GG, K)

        Builders.cleaning(env, K, clean, base_name, base_name)
    end
end

end  # GreedyGraphInc module
