### Modules for dealing with abstract finite metric spaces

module MetricSpace

using Distances

abstract type AbsFMS end
"""
    metric(space::AbsFMS, x, y)

Computes the distance between points `x` and `y` in the given `space`.
"""
#function metric end

function original(m::AbsFMS, i::Int)
    return i
end



"""
    size( space::AbsFMS )

   Return the number of points in the finite metric space (i.e., n).
"""
#function size end


struct PointsSpace{PType} <: AbsFMS
    #n::Int  # Number of points
    P::Vector{PType}
end

function dist(P::PointsSpace{PType}, x, y)::Float64 where {PType}
    if (x == y)
        return 0.0
    end
    return euclidean(P.P[x], P.P[y])
end

function dist_real(P::PointsSpace{PType}, x, y_real)::Float64 where {PType}
    return euclidean(P.P[x], y_real)
end


function Base.size(P::PointsSpace{PType}) where {PType}
    return length(P.P)
end




####################################################################
# MPointsSpace: Metric space defined by a matrix.
# Columns are the points.
####################################################################
struct MPointsSpace{PType} <: AbsFMS
    m::Matrix{PType}
    n::Int     # Number of points

    function MPointsSpace(_m::Matrix, _n::Int = 0)
        if _n == 0
            _n = size(_m, 2)
        end

        mps = new{eltype(_m)}(_m, _n)
        @assert(0 < mps.n <= size(_m, 2))

        return mps
    end
end


#function  MPointsSpace{PType}( _m::Matrix{PType} ) where {PType}
#    return  MPointsSpace( _m, size( _m, 2 ) )
#end


function dist(P::MPointsSpace{PType}, x, y)::Float64 where {PType}
    if (x == y)
        return 0.0
    end
    s = zero(PType)
    @inbounds @simd for i in 1:size(P.m, 1)
        s += (P.m[i, x] - P.m[i, y])^2
    end
    return sqrt(Float64(s))
end

function dist_real(P::MPointsSpace{PType}, x, y_real) where {PType}
    s = zero(PType)
    @inbounds @simd for i in 1:size(P.m, 1)
        s += (P.m[i, x] - y_real[i])^2
    end
    return sqrt(Float64(s))
end

function Base.size(P::MPointsSpace{PType}) where {PType}
    return P.n #size( P.m, 2 )
end

####################################################################
# PermutMetric: A permutation of a finite metric space.
####################################################################
struct PermutMetric{MetricType} <: AbsFMS
    n::Int  # Number of points
    m::MetricType
    I::Vector{Int}
end

function original(m::PermutMetric{MetricType}, i::Int) where {MetricType}
    return m.I[i]
end

function PermutMetric(_m::MetricType) where {MetricType}
    _n = size(_m)
    return PermutMetric(_n, _m, [i for i ∈ 1:_n])
end

function PermutMetric(_m::MetricType, _I::Vector{Int}) where {MetricType}
    return PermutMetric{MetricType}(size(_m), _m, deepcopy(_I))
end

#function  new_permutation(_m::PermutMetric{MetricType}, _I::Vector{Int} ) where {MetricType}
#    return PermutMetric{MetricType}( size( _m ), _m.m, _I )
#end




function dist(P::PermutMetric{MetricType}, x::Int, y::Int)::Float64 where {MetricType}
    if (x == y)
        return 0.0
    end
    return dist(P.m, P.I[x], P.I[y])
end

function dist_real(P::PermutMetric{MetricType}, x, y_real) where {MetricType}
    return dist_real(P.m, P.I[x], y_real)
end

function Base.size(P::PermutMetric{MetricType}) where {MetricType}
    return P.n
end

function swap!(P::PermutMetric{MetricType}, x, y) where {MetricType}
    if x == y
        return
    end
    P.I[x], P.I[y] = P.I[y], P.I[x]
end


####################################################################
# SpherePMetric: A permutation of a finite metric space, where the
#    distance is angular between the points. The base point (b_point)
#    is the one that the angles are defined in reference to.
####################################################################
struct SpherePMetric{MetricType} <: AbsFMS
    b_point::Int
    m::MetricType
    I::Vector{Int}
    D::Vector{Float64}   # The distances of the points to the base point
end

function SpherePMetric(_m::MetricType, b_point::Int) where {MetricType}
    return SpherePMetric(b_point, _m, Vector{Int}(), Vector{Float64}())
end

#=
function  SpherePMetric(_m::MetricType, _b_point::Int, _I::Vector{Int} ) where {MetricType}
    return SpherePMetric{MetricType}( _b_point, _m, deepcopy(_I) )
end
=#


function Base.push!(
    P::SpherePMetric{MetricType},
    pnt::Int,
    dist::Float64,
) where {MetricType}
    push!(P.I, pnt)
    push!(P.D, dist)
end

function dist(P::SpherePMetric{MetricType}, x::Int, y::Int)::Float64 where {MetricType}
    if (x == y)
        return 0.0
    end

    ℓ_b_x = P.D[x]
    ℓ_b_y = P.D[y]
    ℓ_x_y = dist(P.m, P.I[x], P.I[y])

    return calculate_angle_facing_a(ℓ_x_y, ℓ_b_x, ℓ_b_y)
end

function Base.size(P::SpherePMetric{MetricType}) where {MetricType}
    return length(P.I)
end

function swap!(P::SpherePMetric{MetricType}, x, y) where {MetricType}
    if x == y
        return
    end
    P.I[x], P.I[y] = P.I[y], P.I[x]
    P.D[x], P.D[y] = P.D[y], P.D[x]
end


######################################################################

function get_points_assigned_to_pos(M, I, D, N, pos, sz)
    J = Vector{Int}()
    x = I[pos]
    for i ∈ 1:sz
        y = I[i]
        d = dist(M, x, y)
        #println( "d: ", d, "  x: ", x, "  y: ", y, "  pos: ", pos, "  i: ", i )
        if ((d < D[i]) || (D[i] < zero(Float64)))
            push!(J, i)
        end
    end
    return J
end

function update_distances(M::AbsFMS, I, D, N, pos, sz)
    x = I[pos]
    if sz - pos > 4096
        Threads.@threads for i ∈ (pos+1):sz
            y = I[i]
            d = dist(M, x, y)
            if (d < D[i]) || (D[i] < zero(Float64))
                D[i] = d
                N[i] = pos
            end
        end
    else
        for i ∈ (pos+1):sz
            y = I[i]
            d = dist(M, x, y)
            if (d < D[i]) || (D[i] < zero(Float64))
                D[i] = d
                N[i] = pos
            end
        end
    end
end


"""
    greedy_permutation_naive( M::AbsFMS, n::Int )

Compute a greedy permutation of a metric space `M` using Gonzalez's algorithm.
The algorithm selects `n` points from `M` such that each selected point
maximizes its minimum distance to the previously selected points.

# Arguments
- `M`: An abstract metric space represented by an `AbsFMS` object.
- `n`: The number of points to select for the greedy permutation. 
       (I.e., this is k the number of centers in the k-center problem.)

# Returns
- `I`: indices of the greedy permutation.
- `D`: minimum distances to the set of selected points. 
       D[n] = 0 if n == size(M).
"""
function greedy_permutation_naive(M::AbsFMS, n::Int)
    # total number of points in the metric space
    sz = size(M)

    I = [i for i ∈ 1:sz]   ## Important: n might be smaller than sz
    N = [1 for i ∈ 1:sz]   ## Nearest center

    # maintain distances for all points (needed for correct argmax over remaining points)
    D = fill(Float64(-1.0), sz)

    # Initialize distances from the first selected point (position 1)
    update_distances(M, I, D, N, 1, sz)

    for i ∈ 2:n
        # choose the farthest point among the remaining points i..m
        pos = argmax(D[i:sz]) + i - 1
        # move the chosen point into position i
        D[i-1] = D[pos]
        I[i], I[pos] = I[pos], I[i]
        # swap the distances accordingly
        D[i], D[pos] = D[pos], D[i]
        update_distances(M, I, D, N, i, sz)
    end
    if n == sz
        D[sz] = zero(Float64)
    end

    return I, D, N
end


@inline function swap!(V::Vector{T}, i::Int, j::Int) where {T}
    if i == j
        return
    end
    V[i], V[j] = V[j], V[i]
end

"""

Greedy permutation, but we always chose the furthest away point that
minimizes the vanity. This is done in two steps. First we find the
furthest point, compute the points assigned to it, and then pick the
point with minimum vanity in this group. This is a weaker version of
k-center clustering (probably 4 approx instead two), that guarantees
that the centers we pick are far away from each other, and they are
not vain 🙂. We don't want our centers to be vain...
"""
function greedy_permutation_vanity(M::AbsFMS, vanity::Vector{Float64}, n::Int)
    # total number of points in the metric space
    sz = size(M)
    v = copy(vanity)

    I = [i for i ∈ 1:sz]   ## Important: n might be smaller than sz
    N = [1 for i ∈ 1:sz]   ## Nearest center

    # maintain distances for all points (needed for correct argmax over remaining points)
    D = fill(Float64(-1.0), sz)

    # Initialize distances from the first selected point (position 1)
    update_distances(M, I, D, N, 1, sz)

    for i ∈ 2:n
        # choose the farthest point among the remaining points i..sz
        tpos = argmax(D[i:sz]) + i - 1

        # Compute all the points assigned to tpos
        J = get_points_assigned_to_pos(M, I, D, N, tpos, sz)

        # Find the entry with minimum vanity assigned to the temporary center tpos
        j_min = argmin(v[j] for j ∈ J)
        pos = J[j_min]

        D[i-1] = D[pos]
        swap!(I, i, pos)
        swap!(D, i, pos)
        swap!(v, i, pos)
        update_distances(M, I, D, N, i, sz)
    end
    if n == sz
        D[sz] = zero(Float64)
    end

    return I, D, N
end

"""
    compute_medoid(P::MPointsSpace)::Int

Computes the exact 1-medoid under squared Euclidean distance (point closest to
the dataset mean) in O(n*d) time, matching DiskANN.
"""
function compute_medoid(P::MPointsSpace)::Int
    dim, n = size(P.m, 1), P.n
    μ = zeros(Float64, dim)
    @inbounds for j ∈ 1:n
        for i ∈ 1:dim
            μ[i] += Float64(P.m[i, j])
        end
    end
    μ ./= n

    best_idx = 1
    best_dist = Inf
    @inbounds for j ∈ 1:n
        s = 0.0
        for i ∈ 1:dim
            d = Float64(P.m[i, j]) - μ[i]
            s += d * d
        end
        if s < best_dist
            best_dist = s
            best_idx = j
        end
    end
    return best_idx
end

function compute_medoid(P::PermutMetric)::Int
    orig_medoid = compute_medoid(P.m)
    idx = findfirst(==(orig_medoid), P.I)
    return isnothing(idx) ? 1 : idx
end

function compute_medoid(P::AbsFMS; sample_size::Int = 500)::Int
    n = size(P)
    k = min(n, sample_size)
    Step = max(1, n ÷ k)
    cand = collect(1:Step:n)
    best_idx = cand[1]
    best_sum = Inf
    for c ∈ cand
        s = 0.0
        for o ∈ cand
            s += dist(P, c, o)
        end
        if s < best_sum
            best_sum = s
            best_idx = c
        end
    end
    return best_idx
end



"""
calculate_angle_a(a, b, c)

Calculates the angle (in radians) opposite side 'a'
given the lengths of the three sides a, b, and c using the Law of Cosines.
"""
function calculate_angle_facing_a(a::Real, b::Real, c::Real)::Float64
    # --- 1. Input Validation ---

    # Check if lengths are positive
    if a < 0 || b < 0 || c < 0
        error("Edge lengths must be positive numbers.")
    end

    f_verify = false
    if f_verify
        # Verify the Triangle Inequality
        if (a + b) < 1.000001*c || (a + c) < 1.00001*b || (b + c) < 1.00001*a
            println("a+b: ", a+b, " >= ", c)
            println("a+c: ", a+c, " >= ", b)
            println("b+c: ", b+c, " >= ", a)
            flush(stdout)
            error(
                "The given edge lengths do not form a " *
                "valid triangle (Triangle Inequality violated).",
            )
        end
    end

    if iszero(a)
        return 0.0
    end

    # think about angle(a) in the limit as b goes to zero...
    if iszero(b) || iszero(c)
        return π / 2.0
    end

    # --- 2. Law of Cosines Calculation ---

    # The formula is: a^2 = b^2 + c^2 - 2bc * cos(alpha)
    # Rearranged to find cos(alpha): cos(alpha) = (b^2 + c^2 - a^2) / (2 * b * c)

    numerator = b^2 + c^2 - a^2
    denominator = 2 * b * c

    # Calculate the cosine of the angle
    cos_alpha = clamp(numerator / denominator, -1.0, 1.0)

    # Use acos (arc cosine) to find the angle in radians
    # Julia's built-in math functions (like acos) are always available.
    alpha_radians = acos(cos_alpha)

    return alpha_radians
end



# PermutMetric: Allows permuting (renaming) vertices in the metric on
# the fly. swap! performs the renaming.
export AbsFMS, PointsSpace
export MPointsSpace
export PermutMetric, SpherePMetric

export dist, dist_real, original
export swap!

# 
export greedy_permutation_naive
export greedy_permutation_vanity
export compute_medoid

end
