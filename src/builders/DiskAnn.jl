# Disk Ann graph builder
module DiskAnn

export BDiskAnn
export DAInitGraph, GInitBinTree, GInitEmpty, GInitRandom

##############################################################3

using NNGlobal
using Utils
using ..Builders

import DiskAnnBasic
using MetricSpace
using GraphSearch
using TimerOutputs
using NNSearchGraph
using LoadSave
using Graphs
using Pruner
using AlgoParams

import Cleaner

@enum DAInitGraph GInitEmpty GInitRandom GInitBinTree

struct BDiskAnn <: AbsBuilder
    α::Float64
    R::Int
    R_clean::Int
    L::Int

    init::DAInitGraph
    CL::Cleaner.AbsCleaner
end


function get_init_string(nnc::BDiskAnn)
    if nnc.init == GInitEmpty
        return "E"
    end
    if nnc.init == GInitRandom
        return "R"
    end
    if nnc.init == GInitBinTree
        return "B"
    end
    error("Unknown init?")
end


function inner_init_graph(nnc::BDiskAnn, n, K, R, timer)
    if nnc.init == GInitEmpty
        printlnf(K.base_name, ": Stage 1: Empty graph...")
        @timeit timer "empty graph" K.G = DiGraph(n)
        return
    end
    if nnc.init == GInitRandom
        printlnf(K.base_name, ": Stage 1: Random graph...")
        @timeit timer "Rand Graph" K.G = generate_directed_random_graph(n, R)
        return
    end
    if nnc.init == GInitBinTree
        printlnf(K.base_name, ": Stage 1: Directed binary tree...")
        @timeit timer "Binary tree" K.G = generate_directed_binary_tree(n)
    end
end


function inner_build_graph(nnc::BDiskAnn, env::NEnv, params::AlgParams, m, n, base_name, K)
    set!(K, base_name, base_name)
    if load_graph(env, params, K)
        return K, true
    end

    inner_init_graph(nnc, n, K, params.R, env.T)
    K.entry = (nnc.init == GInitBinTree) ? 1 : compute_medoid(m)

    return K, false
end

function Builders.build_graph(
    env::NEnv,
    params::AlgParams,
    nnc::BDiskAnn,
    m_i::AbstractMatrix,
    base_name_ignored::String = "";
    clean::Int = 2,
)
    base_name =
        base_name_ignored *
        Cleaner.get_desc(nnc.CL) *
        get_init_string(nnc) *
        "_" *
        "α" *
        num2str_u(nnc.α)

    n = env.n
    m = MPointsSpace(m_i, n)
    K = NNGraph(params, m, n, DiGraph{Int64}(), base_name)
    @timeit env.T base_name begin
        if clean == 2
            K, f_load = inner_build_graph(nnc, env, params, m, n, base_name, K)
            if f_load
                push!(env.GG, K)
                return
            end
            Cleaner.clean(nnc.CL, K, params.L, clean, env.T)
            push!(env.GG, K)
            save_graph(env, K)
            return
        end

        for t ∈ 0:clean
            new_base_name = base_name * "_c" * num2str_u(t)
            set!(K, new_base_name, new_base_name)
            f_load = false
            if t == 0
                K, f_load = inner_build_graph(nnc, env, params, m, n, new_base_name, K)
            else
                f_load = load_graph(env, params, K)
            end
            if (!f_load) && (t > 0)
                α_pass = (clean >= 2 && t == 1) ? params.α_init : params.α
                Cleaner.clean(nnc.CL, K, params.L, 1, env.T; alphas = [α_pass])
            end
            push!(env.GG, K)
            if !f_load
                save_graph(env, K)
            end
            K = deepcopy(K)
        end
    end
end

end
