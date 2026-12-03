module DiskAnnExt

export BDiskAnnExt
export build_graph

###################################################################

using TimerOutputs
using Graphs
using Random

using NNGlobal
using Utils
using ..Builders

import DiskAnnBasic
using MetricSpace
using GraphSearch
using NNSearchGraph
using LoadSave
using Pruner
using AlgoParams
import Cleaner


@kwdef struct BDiskAnnExt <: AbsBuilder
    f_hop_clean::Bool = false
    f_binary_tree::Bool = false
    f_empty::Bool = false
    T::Union{TimerOutput,Nothing} = nothing
    R::Int = -1
    L::Int = -1
    n::Int = 0
end

###############################################################################

function my_inner_build_graph(
    _env::NEnv,
    params::AlgParams,
    info::BDiskAnnExt,
    m::AbsFMS,
    _base_name::String,
)
    n = params.n
    empty_str = info.f_empty ? "E" : ""
    binary_str = info.f_binary_tree ? "B" : ""
    hop_clean_str = info.f_hop_clean ? "_H" : ""
    base_name = _base_name * empty_str * binary_str * hop_clean_str

    K = NNGraph(params, m, params.n, DiGraph{Int64}(), base_name)
    set!(K, base_name, base_name)
    if load_graph(_env, params, K, info.L, info.R)
        return K, true
    end

    if info.f_empty
        printlnf(K.base_name, ": Stage 1: Empty graph...")
        K.G = DiGraph(n)
    elseif info.f_binary_tree
        printlnf(K.base_name, ": Stage 1: Directed binary tree...")
        @timeit info.T "Binary tree" K.G = generate_directed_binary_tree(n)
    else
        printlnf(K.base_name, ": Stage 1: Random graph...")
        @timeit info.T "Rand Graph" K.G = generate_directed_random_graph(n, params.R)
    end
    K.entry = info.f_binary_tree ? 1 : compute_medoid(m)

    return K, false
end


function Builders.build_graph(
    _env::NEnv,
    params::AlgParams,
    info::BDiskAnnExt,
    m_i::AbstractMatrix,
    base_name::String;
    clean::Int = 2,
)
    m = MPointsSpace(m_i, params.n)
    K = NNGraph(params, m, params.n, DiGraph{Int64}(), "disk_ann")

    @timeit info.T base_name begin
        m = MPointsSpace(m_i, params.n)
        if clean == 2
            @timeit info.T "building" begin
                K, f_load = my_inner_build_graph(_env, params, info, m, base_name)
                if f_load
                    push!(_env.GG, K)
                    return K
                end
            end

            Cleaner.cleaning_ext(
                _env,
                params,
                K,
                clean,
                base_name,
                base_name,
                f_hop_clean = info.f_hop_clean,
            )
            return K
        end
        # The intial graph 
        @timeit info.T "building" begin
            new_base_name = base_name * "_c0"
            set!(K, new_base_name, new_base_name)
            K, f_load = my_inner_build_graph(_env, params, info, m, new_base_name)
            if !f_load
                save_graph(_env, K)
            end
            push!(_env.GG, K)
        end
        # Reset the base name, so we dont get c0c5...
        #set!( K, base_name, base_name )
        #≤ 
        # Now do the cleaning clean times...
        Cleaner.cleaning_ext(
            _env,
            params,
            K,
            clean,
            base_name,
            base_name,
            f_hop_clean = info.f_hop_clean,
            f_save_all = true,
        )
    end

    return K
end

end
