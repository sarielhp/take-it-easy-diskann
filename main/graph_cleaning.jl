# Graph cleaning and pruning diagnostics

function count_unused_edges(env::NEnv, params::AlgParams, K::NNAbsGraph)
    pair_counts = Dict{Tuple{Int,Int},Int}()

    function count_an_edge(i, j)
        pair = (i, j)
        pair_counts[pair] = get(pair_counts, pair, 0) + 1
    end

    n = size(K.m)
    ws = SearchWorkspace(n)
    for p ∈ 1:n
        find_k_lowest_f_greedy(
            K.G,
            K.entry,
            params.L,
            j -> dist(K.m, j, p);
            edge_func = count_an_edge,
            ws = ws,
        )
    end

    missing_count = 0
    for graph_edge in edges(K.G)
        pair = (src(graph_edge), dst(graph_edge))
        if !haskey(pair_counts, pair)
            missing_count += 1
        end
    end
    return missing_count, pair_counts
end

function rm_unused_edges(
    env::NEnv,
    params::AlgParams,
    _K::NNAbsGraph,
    threshold::Int = 0,
)
    missing, pair_counts = count_unused_edges(env, params, _K)
    if missing == 0
        return
    end

    K = copy_graph(_K)
    for edge in collect(edges(K.G))
        pair = (src(edge), dst(edge))
        if get(pair_counts, pair, 0) <= threshold
            rem_edge!(K.G, edge)
        end
    end
    K.base_name = K.base_name * ".rm"
    K.desc = K.desc * ".rm"
    K.filename = K.filename * ".rm"
    push!(env.GG, K)
    save_graph(env, K)
end
