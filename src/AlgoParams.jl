module AlgoParams

export AlgParams

@kwdef mutable struct AlgParams
    α::Float64 = 1.2          # Main pruning parameter (Pass 2+ in Vamana)
    α_init::Float64 = 1.0     # Pass 1 pruning parameter in two-pass Vamana
    β::Float64 = 1.2
    L::Int = 40
    R::Int64 = 20             # Max out-degree
    R_clean::Int64 = 23       # Degree threshold before triggering prune
    n::Int = 0
    ring_factor::Float64 = 1.1
    ub_max_degree::Int = 200
end

end
