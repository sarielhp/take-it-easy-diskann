#### Hybrid Pruner: Angular anchors + Vamana RobustPrune

module PHybrid

export PrunerHybrid

using Graphs
using Utils, LoadSave, NNGlobal, NNSearchGraph
using MetricSpace
using GraphSearch
using ..Pruner
using ..Pruner.PDiskAnn

struct PrunerHybrid <: AbsPruner
    α::Float64
    R::Int
    R_clean::Int
    L::Int
    k_ang::Int
    f_vanity::Bool
end

function PrunerHybrid(
    α::Float64,
    R::Int,
    R_clean::Int,
    L::Int;
    k_ang::Int = max(2, R ÷ 4),
    f_vanity::Bool = false,
)
    return PrunerHybrid(α, R, R_clean, L, k_ang, f_vanity)
end

function Pruner.is_prune_point(pr::PrunerHybrid, m::AbsFMS, p_base::Int, q::Int, r::Int)
    return pr.α * dist(m, q, r) <= dist(m, p_base, r)
end

Pruner.get_desc(pr::PrunerHybrid) = "Hyb" * string(pr.k_ang)

function Pruner.with_alpha(pr::PrunerHybrid, α::Float64)
    return PrunerHybrid(α, pr.R, pr.R_clean, pr.L, pr.k_ang, pr.f_vanity)
end

function Pruner.is_prune_required(pr::PrunerHybrid, _m::AbsFMS, G::DiGraph, p::Int)::Bool
    return outdegree(G, p) > pr.R_clean
end

function Pruner.prune_out(pr::PrunerHybrid, m::AbsFMS, p::Int, V::Set{Int})
    V_clean = Set{Int}(v for v ∈ V if v != p)
    if isempty(V_clean)
        return Set{Int}()
    end

    k_ang = min(pr.k_ang, pr.R, length(V_clean))
    out_ang = if k_ang > 0
        res = [(v, dist(m, p, v)) for v ∈ V_clean]
        Set{Int}(Pruner.prune_angular_list(k_ang, m, p, res, pr.f_vanity))
    else
        Set{Int}()
    end

    rem_R = pr.R - length(out_ang)
    if rem_R <= 0
        return out_ang
    end

    rem_V = setdiff(V_clean, out_ang)
    if isempty(rem_V)
        return out_ang
    end

    out_da = disk_ann_prune_out(pr.α, rem_R, m, p, rem_V)
    return union(out_ang, out_da)
end

end
