module SelfFixInc


export BSelfFixInc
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


struct BSelfFixInc <: AbsBuilder
    bFactor::Float64
end

###############################################################################


##################################################################
# Self fixing NN-Graph

function nng_build!(
    env::NEnv,
    params::AlgParams,
    m::PermutMetric{FMS},
    base_name::String,
    factor::Float64 = 1.1,
) where {FMS}
    n = env.n
    @assert(size(m) == n)
    K = NNGraph(params, m, n, env.init_graph(n, params.ub_max_degree))
    set!(K, base_name, base_name)
    f_load, H, I, D, K.filename, loaded_params =
        load_graph_permutation_radii(env, params, base_name)
    if f_load
        K.m = PermutMetric(m.m, I)
        K.G = H
        K.params = loaded_params
        return K.m, K, D
    end

    qadii, R = Builders.queue_points(K.m, n)
    ws = SearchWorkspace(n)

    i::Int = 2
    while !isempty(qadii)
        curr, r_curr = queue_get_next(env, K, qadii; ws = ws)
        Builders.update_metric_queue_and_radii(m, qadii, R, i, curr, r_curr)

        nn_add_edges_hop!(env, K, m, i, r_curr, factor, true; ws = ws)

        # The self fixing part - we do da_clean on random vertices
        if i > 128
            for t ∈ 1:12
                r = rand(1:i)
                Cleaner.da_clean_inner_vertex(env, params, K, r, true; ws = ws)
            end
        end

        if (i & 0xfff) == 0
            println("i: ", i, " edges: ", ne(K.G))
        end
        i += 1
    end

    save_graph_permutation_radii(env, params, K.G, m.I, R, base_name; entry = K.entry)

    return m, K, R
end


function Builders.build_graph(
    env::NEnv,
    params::AlgParams,
    info::BSelfFixInc,
    m_i::AbstractMatrix,
    base_name::String;
    clean::Int = 2,
)

    desc = baseD = base_name * "_" * num2str_u(info.bFactor)
    printlnf(
        "\n",
        baseD,
        ": Self-fixing Incremental graph construction (",
        info.bFactor,
        ")",
    )
    m_inc = PermutMetric(MPointsSpace(m_i, env.n))

    @timeit env.T baseD begin
        @timeit env.T "building" m_inc, K, _ =
            nng_build!(env, params, m_inc, baseD, info.bFactor)
        push!(env.GG, K)
        Cleaner.cleaning_ext(env, params, K, clean, baseD, desc; f_shortcut = true)
    end
end


end  # Self fix incremental
