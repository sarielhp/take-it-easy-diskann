module NNSearchGraph

using Graphs
using MetricSpace
using GraphSearch
using AlgoParams

abstract type NNAbsGraph{FMS} end

export NNGraph, NNAbsGraph

export desc!
export set!
export set_entry!
export copy_graph
export nn_distance

###########################################################################

mutable struct NNGraph{FMS<:AbsFMS} <: NNAbsGraph{FMS}
    params::AlgParams
    m::FMS
    n::Int
    G::DiGraph{Int}
    entry::Int
    base_name::String
    desc::String
    filename::String
end

function copy_graph(K::NNGraph{FMS}) where {FMS}
    return NNGraph{FMS}(
        deepcopy(K.params),
        K.m,
        K.n,
        deepcopy(K.G),
        K.entry,
        K.base_name,
        K.desc,
        K.filename,
    )
end

function NNGraph(
    _params::AlgParams,
    _m::FMS,
    _n::Int,
    G::DiGraph{Int},
    _desc::String = "";
    entry::Int = 1,
) where {FMS}
    return NNGraph{FMS}(_params, _m, _n, G, entry, _desc, _desc, "")
end

function desc!(K::NNAbsGraph, _desc::String)
    K.desc = _desc
end

function set!(K::NNAbsGraph, _base_name::String, _desc::String)
    K.base_name = _base_name
    K.desc = _desc
end

function set_entry!(K::NNAbsGraph, entry::Int)
    K.entry = entry
end

"""
    nn_distance(env, K::NNAbsGraph, q::Int; ws = nothing)

Return the approximate nearest-neighbor distance to vertex `q` in `K`.
"""
function nn_distance(env, K::NNAbsGraph, q::Int; ws::Union{Nothing,SearchWorkspace} = nothing)
    result, _, _, _, _ = find_k_lowest_f_greedy(
        K.G,
        K.entry,
        K.params.L,
        j -> dist(K.m, j, q);
        ws = ws,
    )
    return result[1].dist
end

end
