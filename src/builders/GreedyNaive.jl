"""
    GreedyNaive

    This module implements the NN Graph as describe in the paper
    "The road to the closest point is paved by good neighbors". 

    This is implemented in quadratic time (!) but using several
    threads [so might be fast]. Unlike the implementation in
    greedy_graph.jl which follows the regular incremental construction
    framework.

"""

module GreedyNaive

export BGreedyNaive
#export   build_graph

######################################################

using NNGlobal
using Utils
using ..Builders

using AlgoParams
using NNSearchGraph
import DiskAnnBasic
using MetricSpace
using GraphSearch
using NNSearchGraph
using TimerOutputs
using LoadSave
using Utils
using Graphs
#using   Threads

# Compute for each point the sequence of nearest neighbors to it in
# the sequence of all points. We connect two points if they are
# consecutive in the sequence. In addition, we connect the last d
# elements in this sequence to the query/ith point.
struct BGreedyNaive <: AbsBuilder
    ε::Float64
    I::Vector{Int}
    R::Vector{Float64}
end


function naive_greedy_graph(
    info::BGreedyNaive,
    env::NEnv,
    params::AlgParams,
    base_name::String,
    n,
    m_i,
)
    PS = MPointsSpace(m_i, n)
    m = PermutMetric(PS, info.I)
    K = NNGraph(params, m, n, env.init_graph(n, params.ub_max_degree))
    G, m = K.G, K.m
    factor = 1.0 / info.ε

    f_load, H, I, _, K.filename, loaded_params =
        load_graph_permutation_radii(env, params, base_name)
    if f_load
        K.m = PermutMetric(m.m, I)
        K.G = H
        K.params = loaded_params
        return K
    end

    # This is O(n^2), so we parallelize it.
    # A lock is needed because add_edge! is not thread-safe.
    graph_lock = ReentrantLock()
    Threads.@threads for i ∈ 1:(n-1)
        for j ∈ (i+1):n
            dist(m, i, j) < factor * info.R[j-1] && lock(graph_lock) do
                add_edge!(G, i, j)
            end
        end
    end

    save_graph_permutation_radii(env, params, G, m.I, info.R, base_name)

    return K
end


function Builders.build_graph(
    env::NEnv,
    params::AlgParams,
    info::BGreedyNaive,
    m_i::AbstractMatrix,
    base_name::String;
    clean::Int = 2,
)
    base_name = base_name * "_" * num2str_u(info.ε)

    printlnf("Building greedy_naive graph ε: ", info.ε)
    n = params.n
    @timeit env.T base_name begin
        @timeit env.T "building" begin
            K = naive_greedy_graph(info, env, params, base_name, n, m_i)
        end

        set!(K, base_name, base_name)
        push!(env.GG, K)

        Builders.cleaning(env, K, clean, base_name, base_name)
    end
end


end
