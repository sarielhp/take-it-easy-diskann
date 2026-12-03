module IncGraph

export BIncGraph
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
using DataStructures
import Cleaner


@kwdef struct BIncGraph <: AbsBuilder
    factor::Float64 = 1.1
    f_prune::Bool = false
    f_shortcut::Bool = false
    f_shortcut_clean::Bool = false
    f_hop_add::Bool = false
    f_path_all::Bool = false
    f_monotone::Bool = false
end

###############################################################################




"""
Build the nearest-neighbor search graph together with its permutation.
The permutation is encoded in the permutation metric (i.e., m(i) is
the i point in the greedy permutation).
"""
function nng_build_and_permut!(
    env::NEnv,
    params::AlgParams,
    m::PermutMetric{FMS},
    base_name::String,
    info::BIncGraph,
) where {FMS}
    n = env.n
    #printlnf( m.I )
    @assert(size(m) == n)
    K = NNGraph(params, m, n, env.init_graph(n, params.ub_max_degree))
    set!(K, base_name, base_name)

    f_load, H, I, D, K.filename, loaded_params =
        load_graph_permutation_radii(env, params, base_name)
    if f_load
        K.m = PermutMetric(m.m, I)
        K.G = H
        K.params = loaded_params
        return K, D
    end

    qadii, R = queue_points(K.m, n)
    ws = SearchWorkspace(n)

    i::Int = 2
    while !isempty(qadii)
        curr, r_curr = queue_get_next(env, K, qadii; ws = ws)
        r_i = qadii[i]
        update_metric_queue_and_radii(m, qadii, R, i, curr, r_curr)

        if info.f_hop_add
            N = nn_add_edges_hop!(
                env,
                K,
                m,
                i,
                r_i,
                info.factor,
                info.f_path_all,
                info.f_monotone;
                ws = ws,
            )
        else
            N = nn_add_edges!(
                env,
                params,
                K.G,
                m,
                i,
                r_i,
                info.factor;
                entry = K.entry,
                ws = ws,
            )
        end

        if info.f_shortcut
            Cleaner.clean_shortcut_vertex(env, params, K, i; ws = ws)
        end

        if info.f_prune || info.f_shortcut
            for v ∈ N
                if outdegree(K.G, v) > 4 * params.R
                    U = Set{Int}(outneighbors(K.G, v))
                    DiskAnnBasic.robust_prune_vertex!(K, v, U)
                end
            end
        end

        if info.f_shortcut_clean && ((i > 128) && is_power_of_four(i))
            clean_shortcut(env, K, i)
        end

        i += 1
    end

    save_graph_permutation_radii(env, params, K.G, m.I, R, base_name; entry = K.entry)

    return K, R
end

function str_flags(info::BIncGraph)
    s = num2str_u(info.factor)

    if info.f_prune
        s = s * "P"
    end
    if info.f_shortcut
        s = s * "S"
    end
    if info.f_shortcut_clean
        s = s * "_SC_"
    end
    if info.f_hop_add
        s = s * "H"
    end
    if info.f_path_all
        s = s * "_PA_"
    end
    if info.f_monotone
        s = s * "M"
    end

    return s
end

function Builders.build_graph(
    env::NEnv,
    params::AlgParams,
    info::BIncGraph,
    m_i::AbstractMatrix,
    base_name::String;
    clean::Int = 2,
)
    base_name = base_name * str_flags(info)
    printlnf("Building " * base_name * " (Inc) graph")

    n = env.n
    m_inc = PermutMetric(MPointsSpace(m_i, n))
    @timeit env.T base_name begin
        @timeit env.T "building" begin
            K, _ = nng_build_and_permut!(env, params, m_inc, base_name, info)
        end

        set!(K, base_name, base_name)
        push!(env.GG, K)

        Cleaner.cleaning_ext(
            env,
            params,
            K,
            clean,
            base_name,
            base_name;
            f_shortcut = info.f_shortcut,
        )
    end
end


end  # IncGraph module
