# Graph search and query functions

function nng_nn_search_all(
    env::NEnv,
    K::NNAbsGraph,
    q::Int,
    L::Int = 20;
    ws::Union{Nothing,SearchWorkspace} = nothing,
)
    result, _, visited, visited_out, _ =
        find_k_lowest_f_greedy(K.G, K.entry, L, j -> dist(K.m, j, q); ws = ws)

    return result, visited, visited_out
end


"""
Returns only the distance to the nearest neighbor.
"""
function nng_nn_search_reg(env, K::NNAbsGraph, q::Int)
    result, _ = nng_nn_search_all(env, K, q, K.params.L)

    return result[1].dist
end


function shortcut_path(path::Vector{Tuple{Int,Float64}}, β::Float64 = 1.1)
    opath = Vector{Tuple{Int,Float64}}()
    if length(path) < 3
        return opath
    end
    i = length(path)
    curr = path[i][2]
    push!(opath, path[i])
    f_prev = true;
    i -= 1
    while i > 0
        v, v_val = path[i]
        if (v_val < curr/β) || (i == 1)
            if f_prev
                f_prev = false
            else
                push!(opath, (v, v_val))
                f_prev = true;
                curr = v_val
            end
        else
            f_prev = false;
        end
        i -= 1
    end
    return opath
end


function nng_nn_search_print(
    env,
    K::NNAbsGraph,
    q_real,
    k::Int,
    ℓ::Float64;
    ws::Union{Nothing,SearchWorkspace} = nothing,
)
    result_g, cost_g, _, _, path =
        find_k_lowest_f_greedy(K.G, K.entry, k, j -> dist_real(K.m, j, q_real); ws = ws)

    dist_g = result_g[1].dist
    f_exact_g = (dist_g <= ℓ * (1.0 + 1e-5) + 1e-12)
    s_dist_g = f_exact_g ? "Exact" : @sprintf("%12g", dist_g)

    str = @sprintf("k: %4d: cost: %7d   d: %s", k, cost_g, s_dist_g)
    return str, f_exact_g, [Float64(k), Float64(cost_g)]
end

function nng_nn_search_exact(
    env,
    K::NNAbsGraph,
    q_real,
    k::Int,
    ℓ::Float64;
    f_aggressive = false,
    ws::Union{Nothing,SearchWorkspace} = nothing,
)
    result_g, cost_g, _, _, _ = find_k_lowest_f_greedy(
        K.G,
        K.entry,
        k,
        j -> dist_real(K.m, j, q_real);
        top_count = 100,
        f_aggressive = f_aggressive,
        ws = ws,
    )

    dist_g = result_g[1].dist
    f_exact_g = (dist_g <= ℓ * (1.0 + 1e-5) + 1e-12)
    return f_exact_g, cost_g, dist_g, result_g
end


function nn_search_brute_force(n, m_i, q_real)::Float64
    dst::Float64 = euclidean(m_i[:, 1], q_real)
    for j ∈ 2:n
        new_dst = euclidean(m_i[:, j], q_real)
        if (new_dst < dst)
            dst = new_dst
            if (dst == 0.0)
                printlnf("DST: ", euclidean(m_i[:, j], q_real))
                printlnf("j: ", j)
            end
        end
    end

    return dst
end


function nn_search_brute_force_top(n, m_i, q_real, top)
    result = PriorityQueue{Int,Float64}(Base.Reverse)

    f_threshold = false
    threshold = -1.0
    for j ∈ 1:n
        new_dst = euclidean(m_i[:, j], q_real)
        if (f_threshold && (new_dst > threshold))
            continue
        end
        enqueue!(result, j, new_dst)
        if length(result) > top
            dequeue!(result)
            f_threshold = true
            _, threshold = peek(result)
        end
    end

    rs = collect(result)
    reverse!(rs)
    I = [first(r) for r ∈ rs]
    D = [r[2] for r ∈ rs]

    @assert(length(I) == top)
    @assert(typeof(I) == Vector{Int64})
    @assert(typeof(D) == Vector{Float64})

    return I, D
end
