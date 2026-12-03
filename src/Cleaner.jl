module Cleaner

export AbsCleaner
export CleanerInfo, CleanerPerm
export clean
export cleaning_ext
export da_clean_inner_vertex
export robust_prune_hop!
export get_desc
export clean_shortcut

########################################################################

using Utils, LoadSave
using NNGlobal
using NNSearchGraph
using Pruner, Graphs
using TimerOutputs
using Random
using GraphSearch
using MetricSpace
using DiskAnnBasic
using AlgoParams

abstract type AbsCleaner end

get_n(a::AbsCleaner) = error("Function 'get_n' not implemented: $(typeof(a))")
get_L(a::AbsCleaner) = error("Function 'get_L' not implemented: $(typeof(a))")
get_pr(a::AbsCleaner) = error("Function 'get_pr' not implemented: $(typeof(a))")
get_desc(a::AbsCleaner) = ""

###################################################################

struct CleanerInfo <: AbsCleaner
    pr::AbsPruner
    L::Int
    n::Int
end

get_n(CI::CleanerInfo) = CI.n
get_L(CI::CleanerInfo) = CI.L
get_pr(CI::CleanerInfo) = CI.pr
get_desc(CI::CleanerInfo) = Pruner.get_desc(CI.pr)

#########################################################

struct CleanerPerm <: AbsCleaner
    pr::AbsPruner
    L::Int
    n::Int
    I::Vector{Int}
    desc::String
end

get_n(CI::CleanerPerm) = CI.n
get_L(CI::CleanerPerm) = CI.L
get_pr(CI::CleanerPerm) = CI.pr
get_desc(CI::CleanerPerm) = CI.desc * Pruner.get_desc(CI.pr)

function get_permutation(CI::AbsCleaner)
    return randperm(get_n(CI))
end

function get_permutation(CI::CleanerPerm)
    return CI.I
end

function clean_inner_vertex(
    pr::AbsPruner,
    L::Int,
    K::NNAbsGraph,
    p::Int;
    f_update_out::Bool = true,
    ws::Union{Nothing,SearchWorkspace} = nothing,
)
    _, _, V, _, _ = find_k_lowest_f_greedy(K.G, K.entry, L, j -> dist(K.m, j, p); ws = ws)

    out = prune_in(pr, K, p, V)
    if f_update_out
        set_out_edges!(K.G, p, out)
    end
    for j ∈ out
        if is_prune_required(pr, K.m, K.G, j)
            prune_vertex!(pr, K, j, Set{Int}([p]))
        elseif !has_edge(K.G, j, p)
            add_edge!(K.G, j, p)
        end
    end
end

function inner_clean(
    CI::AbsCleaner,
    K::NNAbsGraph;
    pr::AbsPruner = get_pr(CI),
    f_update_out::Bool = true,
)
    n = get_n(CI)
    π = get_permutation(CI)
    L = get_L(CI)
    ws = SearchWorkspace(n)

    for i ∈ 1:n
        clean_inner_vertex(pr, L, K, π[i]; f_update_out = f_update_out, ws = ws)
    end

    R_max = get_R(pr)
    for i ∈ 1:n
        p = π[i]
        if outdegree(K.G, p) > R_max
            prune_vertex!(pr, K, p, Set{Int}())
        end
    end

    return K
end

function clean(
    CI::AbsCleaner,
    K::NNAbsGraph,
    L::Int,
    times::Int,
    timer::TimerOutput;
    alphas::Union{Nothing,Vector{Float64}} = nothing,
    f_update_out::Bool = true,
)
    base_pr = get_pr(CI)
    for i ∈ 1:times
        α_pass = if alphas !== nothing
            alphas[i]
        elseif times >= 2 && i == 1
            K.params.α_init
        else
            K.params.α
        end
        pr_pass = with_alpha(base_pr, α_pass)
        printlnf(K.base_name, ": Stage ", i + 1, ": Clean (α=", α_pass, ") ...")
        str = "Clean " * num2str_u(i)
        @timeit timer str inner_clean(CI, K; pr = pr_pass, f_update_out = f_update_out)
    end
    println("K.G: ", ne(K.G))
end

function cleaning_ext(
    env::NEnv,
    params::AlgParams,
    K::NNAbsGraph,
    clean::Int,
    _baseD,
    _desc;
    f_shortcut = false,
    f_save_all = false,
    f_monotone = false,
    f_angular = false,
    f_vanity = false,
    f_hop_clean = false,
    f_update_out = true,
)
    @assert(nv(K.G) == K.n)

    for i ∈ 1:clean
        K = deepcopy(K)
        new_base = _baseD * "_c" * string(i)
        new_desc = _desc * "_c" * string(i)
        set!(K, new_base, new_desc)
        α_pass = (clean >= 2 && i == 1) ? params.α_init : params.α
        f_load = load_graph(env, params, K)
        if !f_load
            printlnf("   ", K.base_name, " :  Cleaning (α=", α_pass, ")...")
            if f_angular
                CI = CleanerInfo(
                    PrunerAngular(params.R, params.R_clean, params.L, f_vanity),
                    params.L,
                    K.n,
                )
                @timeit env.T K.base_name inner_clean(CI, K; f_update_out = f_update_out)
            elseif f_shortcut
                @timeit env.T K.base_name clean_shortcut(env, K)
            else
                @timeit env.T K.base_name da_clean(
                    env,
                    K;
                    α = α_pass,
                    f_hop_clean = f_hop_clean,
                    f_monotone = f_monotone,
                    f_update_out = f_update_out,
                )
            end

            save_graph(env, K)
        end
        if f_save_all || (i == clean)
            push!(env.GG, K)
        end
    end
end

function da_clean_inner_vertex(
    env::NEnv,
    params::AlgParams,
    K::NNAbsGraph,
    p::Int,
    f_hop_clean::Bool = false,
    f_monotone::Bool = false;
    α::Float64 = params.α,
    f_update_out::Bool = true,
    ws::Union{Nothing,SearchWorkspace} = nothing,
)
    max_v = f_monotone ? p : typemax(Int)
    _, _, V, V_v_hop_val, _ = find_k_lowest_f_greedy(
        K.G,
        K.entry,
        params.L,
        j -> dist(K.m, j, p);
        max_v = max_v,
        ws = ws,
    )

    if f_hop_clean
        out = robust_prune_hop!(env, params, K.m, p, V_v_hop_val)
    else
        out = DiskAnnBasic.robust_prune(K, p, V; α = α)
    end

    if f_update_out && !f_monotone
        set_out_edges!(K.G, p, out)
    end

    for j ∈ out
        if (j > p) && f_monotone
            continue
        end

        if outdegree(K.G, j) >= params.R_clean
            U = Set{Int}(outneighbors(K.G, j))
            push!(U, p)
            DiskAnnBasic.robust_prune_vertex!(K, j, U; α = α)
        elseif !has_edge(K.G, j, p)
            add_edge!(K.G, j, p)
            @assert(outdegree(K.G, j) <= params.ub_max_degree)
        end
    end
end

function da_clean_inner(
    _env::NEnv,
    params::AlgParams,
    K::NNAbsGraph,
    π::Vector{Int};
    α::Float64 = params.α,
    f_hop_clean::Bool = false,
    f_monotone::Bool = false,
    f_update_out::Bool = true,
)
    n = params.n
    ws = SearchWorkspace(n)

    for i ∈ 1:n
        p = π[i]
        da_clean_inner_vertex(
            _env,
            params,
            K,
            p,
            f_hop_clean,
            f_monotone;
            α = α,
            f_update_out = f_update_out,
            ws = ws,
        )
    end

    for i ∈ 1:n
        p = π[i]
        if outdegree(K.G, p) > params.R
            DiskAnnBasic.robust_prune_vertex!(K, p, Set{Int}(); α = α)
        end
    end

    return K
end

function da_clean(
    env::NEnv,
    K::NNAbsGraph;
    α::Float64 = K.params.α,
    f_hop_clean::Bool = false,
    f_monotone::Bool = false,
    f_update_out::Bool = true,
)
    n = size(K.m)
    π = randperm(n)
    return da_clean_inner(
        env,
        K.params,
        K,
        π;
        α = α,
        f_hop_clean = f_hop_clean,
        f_monotone = f_monotone,
        f_update_out = f_update_out,
    )
end

function robust_prune_hop!(
    env::NEnv,
    params::AlgParams,
    m,
    p::Int,
    res::Vector{QEntry};
    f_random = true,
    max_len = 5000,
)
    α, R = params.α, params.R

    out = Set{Int}()
    while !isempty(res)
        i = argmin(ent.dist for ent ∈ res)

        v_val = res[i].dist
        ub = v_val * params.ring_factor

        res_filtered = filter(t -> (v_val <= t.dist <= ub), res)
        ihop = argmin(x.v_order for x ∈ res_filtered)

        ent = res_filtered[ihop]
        v = ent.vertex

        if !f_random || (rand(1:2) == 1)
            push!(out, v)
            if length(out) > max_len
                break
            end
        end
        if length(out) >= R
            break
        end
        for idx ∈ length(res):-1:1
            ent_x = res[idx]
            x = ent_x.vertex
            if (x == v) || (α * dist(m, v, x) <= dist(m, p, x))
                delete_fast!(res, idx)
            end
        end
    end

    return out
end

###############################################################

function clean_shortcut_vertex(
    env::NEnv,
    params::AlgParams,
    K::NNAbsGraph,
    v::Int;
    ws::Union{Nothing,SearchWorkspace} = nothing,
)
    if outdegree(K.G, v) > params.R_clean
        U = Set{Int}(outneighbors(K.G, v))
        DiskAnnBasic.robust_prune_vertex!(K, v, U)
    end

    _, _, _, hops, _ =
        find_k_lowest_f_greedy(K.G, K.entry, params.L, j -> dist(K.m, v, j); ws = ws)
    out = Vector{Int}()
    sort!(hops, by = ent -> ent.v_order)
    ℓ = min(params.R, length(hops))
    for i ∈ 1:ℓ
        push!(out, hops[i].vertex)
    end

    add_edges!(K.G, out, v, params.ub_max_degree)

    for x ∈ out
        if outdegree(K.G, x) > params.R_clean
            U = Set{Int}(outneighbors(K.G, x))
            DiskAnnBasic.robust_prune_vertex!(K, x, U)
        end
    end
end

function clean_shortcut(env::NEnv, K::NNAbsGraph, _n::Int = 0)
    n = (_n == 0) ? size(K.m) : _n
    π = randperm(n)
    ws = SearchWorkspace(size(K.m))

    printlnf("Clean shortcut")
    for i ∈ 1:n
        clean_shortcut_vertex(env, K.params, K, π[i]; ws = ws)
    end

    return K
end

end
