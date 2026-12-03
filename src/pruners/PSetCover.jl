#### Pruner implementing DiskAnn+SetCover approach

"""
Selects among all candidates `x` that Apollonius-cover the closest remaining
point `v` the one covering the largest number of remaining candidates.
"""
module PSetCover

export PrunerSetCover

using Graphs
using Utils, LoadSave, NNGlobal, NNSearchGraph
using MetricSpace
using GraphSearch
using TimerOutputs
using ..Pruner

struct PrunerSetCover <: AbsPruner
    α::Float64
    R::Int
    R_clean::Int
    L::Int
end

function Pruner.is_prune_point(pr::PrunerSetCover, m::AbsFMS, p_base::Int, q::Int, r::Int)
    return pr.α * dist(m, q, r) <= dist(m, p_base, r)
end

Pruner.get_desc(pr::PrunerSetCover) = "DASC"
Pruner.with_alpha(pr::PrunerSetCover, α::Float64) =
    PrunerSetCover(α, pr.R, pr.R_clean, pr.L)

function Pruner.is_prune_required(pr::PrunerSetCover, _m::AbsFMS, G::DiGraph, p::Int)::Bool
    return outdegree(G, p) > pr.R_clean
end

# True Apollonius ratio: dist(b, y) / dist(cen, y) >= α iff α * dist(cen, y) <= dist(b, y)
function dist_α(m::AbsFMS, b::Int, cen::Int, y::Int)
    ℓ_b_y = dist(m, b, y)
    ℓ_cen_y = dist(m, cen, y)

    if iszero(ℓ_cen_y)
        return typemax(Float64)
    end
    return ℓ_b_y / ℓ_cen_y
end

function Pruner.prune_out(pr::PrunerSetCover, m::AbsFMS, p::Int, V::Set{Int})
    pts = [o for o ∈ V if o != p]
    k = length(pts)
    out = Set{Int}()
    if k == 0 || pr.R <= 0
        return out
    end

    d_p = Vector{Float64}(undef, k)
    @inbounds for i ∈ 1:k
        d_p[i] = dist(m, p, pts[i])
    end

    D_mat = Matrix{Float64}(undef, k, k)
    @inbounds for i ∈ 1:k
        D_mat[i, i] = 0.0
        for j ∈ (i+1):k
            d = dist(m, pts[i], pts[j])
            D_mat[i, j] = d
            D_mat[j, i] = d
        end
    end

    α = pr.α
    active = trues(k)
    n_active = k

    while n_active > 0 && length(out) < pr.R
        # Find active vertex v_idx closest to p
        v_idx = 0
        v_dist = Inf
        @inbounds for i ∈ 1:k
            if active[i] && d_p[i] < v_dist
                v_dist = d_p[i]
                v_idx = i
            end
        end
        v_idx == 0 && break

        best_x = v_idx
        max_cov = -1
        best_dp = Inf

        @inbounds for x ∈ 1:k
            active[x] || continue
            # x must Apollonius-cover v_idx
            if α * D_mat[x, v_idx] > d_p[v_idx]
                continue
            end

            cov = 0
            for y ∈ 1:k
                if active[y] && (α * D_mat[x, y] <= d_p[y])
                    cov += 1
                end
            end

            if cov > max_cov || (cov == max_cov && d_p[x] < best_dp)
                max_cov = cov
                best_x = x
                best_dp = d_p[x]
            end
        end

        push!(out, pts[best_x])
        @inbounds for y ∈ 1:k
            if active[y] && ((y == best_x) || (α * D_mat[best_x, y] <= d_p[y]))
                active[y] = false
                n_active -= 1
            end
        end
    end

    return out
end

end
