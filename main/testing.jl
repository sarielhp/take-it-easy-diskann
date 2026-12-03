# Testing and validation functions

"""
    Check that the greedy graph has strong connectivity and all the nearest-neighbors are reachable from the first vertex.
"""
function check_greedy_dag_failure_slow(env, m_i, m_q, I, D, factor)
    function nng_nn_search(env, K::NNAbsGraph, q_real, k::Int = 20)
        result, _ = find_k_lowest_f(K.G, 1, k, j -> dist_real(K.m, j, q_real))

        return result[1]
    end

    n_q::Int = env.n_q
    n::Int = env.n

    PS = MPointsSpace(m_i, n)
    m = PermutMetric(PS, I)
    GB = NNGraph(m, n, env)

    nng_greedy_dag!(env, GB, D, n, factor)
    for i ∈ 1:n_q
        real_dist = nn_search_brute_force(n, m_i, m_q[:, i])

        dist = nng_nn_search(env, GB, m_q[:, i], n)[2]

        if (dist != real_dist)
            printlnf("greedy DAG failed for ", factor)
            printlnf("dist      : ", dist)
            printlnf("real_dist : ", real_dist)
            printlnf("Query: ", m_q[:, i])

            G = DiGraph(GB.G)
            dot = plot_graphviz(G)
            write_dot_file(G, "test.dot")

            for e ∈ edges(GB.G)
                printlnf(e)
            end
            printlnf(D)
            exit(-1)
        end
    end
    printlnf("Greedy DAG passed for: ", factor)
end


@kwdef mutable struct TestResults
    desc::String = ""
    succ_rate::Float64 = -1.0
    recall_10::Float64 = -1.0
    avg_cost::Float64 = -1.0
    avg_deg::Float64 = -1.0
    avg_pay::Float64 = -1.0
    n_v::Int = -1
    n_e::Int = -1
    avg_top_100::Float64 = -1.0
    f_aggressive::Bool = false
    params::AlgParams = AlgParams()
end

function test_graph(
    env::NEnv,
    K::NNAbsGraph,
    gt_I,
    gt_D,
    QS,
    n_q::Int64,
    k::Int64;
    f_aggressive = false,
)
    cost::Float64 = 0
    succ::Float64 = 0
    recall_10_sum::Float64 = 0
    top_100_count::Float64 = 0
    total_pay = 0.0

    ws = SearchWorkspace(nv(K.G))
    top10_len = min(10, size(gt_I, 1))

    for i ∈ 1:n_q
        ℓ = gt_D[1, i]
        q = QS.m[:, i]

        f_exact_g, cost_g, dist_g, results =
            nng_nn_search_exact(env, K, q, k, ℓ; f_aggressive = f_aggressive, ws = ws)

        f_hit1 = !isempty(results) && (
            (original(K.m, results[1].vertex) == gt_I[1, i]) ||
            (dist_g <= ℓ * (1.0 + 1e-5) + 1e-12) ||
            f_exact_g
        )

        gt_top_100 = Set(gt_I[:, i])
        query_top_100 = Set(original(K.m, res.vertex) for res ∈ results)
        top_100_count += length(gt_top_100 ∩ query_top_100)

        gt_top_10 = Set(gt_I[1:top10_len, i])
        r10_n = min(10, length(results))
        query_top_10 = Set(original(K.m, results[j].vertex) for j ∈ 1:r10_n)
        recall_10_sum += 100.0 * length(gt_top_10 ∩ query_top_10) / top10_len

        if f_hit1
            succ += 1
            pay = 1.0
        elseif ℓ == 0
            pay = 0.0
        else
            pay = ℓ / dist_g
        end
        cost += cost_g
        total_pay += pay
    end
    cost = cost / n_q
    succ = 100.0 * succ / n_q
    return TestResults(
        desc = K.desc,
        succ_rate = succ,
        recall_10 = recall_10_sum / n_q,
        avg_cost = cost,
        avg_deg = ne(K.G) / nv(K.G),
        avg_pay = total_pay / n_q,
        n_v = nv(K.G),
        n_e = ne(K.G),
        avg_top_100 = top_100_count / n_q,
        f_aggressive = f_aggressive,
        params = K.params,
    )
end


function find_row_by_pairs(df::DataFrame, pairs::Vector{Pair{Symbol,T}} where {T})
    # Start with a bitmask of all 'true'
    mask = trues(nrow(df))

    # Update the mask for each column-value pair
    for (col, val) in pairs
        # If the column doesn't exist, we can't find the row
        if !hasproperty(df, col)
            return -1
        end
        # Use broadcasting .== to check all rows for this specific column
        mask .&= (df[!, col] .== val)
    end

    # Find the index of the first 'true' in the mask
    idx = findfirst(mask)

    # Return index if found, else -1
    return isnothing(idx) ? -1 : idx
end

function is_test_already_done(df, env, params::AlgParams, G, k)
    criteria = [
        :Input => env.input_name,
        :n_input => env.n,
        :n_query => env.n_q,
        :NAME => G.desc,
        :Width => k,
        :env_R => params.R,
        :env_L => params.L,
        :env_alpha => params.α,
        :Hostname => env.hostname,
        :n_v => nv(G.G),
    ]
    row_num = find_row_by_pairs(df, criteria)
    #println( criteria )
    #println( "ROW:", row_num )
    return row_num >= 0
end

function query_testing_recall_rate(
    df::DataFrame,
    env,
    params::AlgParams,
    n_q,
    m_q,
    gt_I,
    gt_D,
    k,
)
    function fill_tuple(ent, params)
        new_row = (
            Input = env.input_name,
            n_input = env.n,
            n_query = env.n_q,
            NAME = ent.desc,
            Width = k,
            SuccRate = ent.succ_rate,
            Recall10 = ent.recall_10,
            AvgCost = ent.avg_cost,
            AvgPay = ent.avg_pay,
            AvgDeg = ent.avg_deg,
            env_R = params.R,
            env_L = params.L,
            env_alpha = params.α,
            n_v = ent.n_v,
            n_e = ent.n_e,
            avg_top_100 = ent.avg_top_100,
            Hostname = env.hostname,
            Date_Time = "_"*env.date_str,
        )
        return new_row
    end
    n_gr = length(env.GG)
    out = Vector{TestResults}()
    QS = MPointsSpace(m_q)

    for g ∈ 1:n_gr
        G = env.GG[g]
        #res = test_graph( env, G, gt_I, gt_D, QS, n_q, k; f_aggressive=false )
        #push!(out, res )
        if is_test_already_done(df, env, G.params, G, k)
            println("Test already done... Skipping.")
            continue
        end
        res = test_graph(env, G, gt_I, gt_D, QS, n_q, k; f_aggressive = true)
        push!(out, res)
    end
    results = sort(out, by = ent -> (-round(Int64, ent.succ_rate), ent.avg_cost))
    for ent ∈ results
        new_row = fill_tuple(ent, params)
        push!(df, new_row, cols = :union)
        @printf(
            "%1s %-25s %4d %%: %6.2f R10: %6.2f P: %6.2f avg_c: %8.2f T100: %6.2f  avg_d: %6.2f\n",
            " ",
            first(ent.desc, 24),
            k,
            ent.succ_rate,
            ent.recall_10,
            ent.avg_pay,
            ent.avg_cost,
            ent.avg_top_100,
            ent.avg_deg
        )
        flush(stdout)
    end
    printlnf("\n");


    #    CSV.write( "saves/performance.csv", df )

    return out
end


function query_testing(env, n, m_i, m_q, gt_I, gt_D)
    n_q::Int = env.n_q
    printlnf("Query testing starting...")
    n_g = length(env.GG)

    QS = MPointsSpace(m_q)
    lens = [1, 2, 4, 8, 16, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90, 100, 160, 320, 1000]


    #printlnf( typeof( n_g ))
    acc = zeros(n_g, 3)
    for i ∈ 1:n_q
        ℓ = gt_D[1, i]
        #ℓ = nn_search_brute_force( n, m_i, m_q[ :, i] )
        #printlnf( "Query ", i, " (", ℓ, "):" )

        line = "FAIL"
        for g ∈ 1:length(env.GG)
            G = env.GG[g]
            f_first = true
            rec = zeros(Float64, 2)
            f_fail = true
            for k ∈ lens
                str, f_exact, perf = nng_nn_search_print(env, G, QS.m[:, i], k, ℓ)
                if f_first
                    f_first = false
                    rec = (perf[1], perf[2], 0)
                end
                if f_exact
                    line = str
                    rec = (perf[1], perf[2], 1)
                    f_fail = false
                    break
                end
            end
            if ! f_fail
                acc[g, :] .+= rec

                @printf("---- %-25s %s\n", G.desc, line)
                flush(stdout)
            end
        end
    end

    return acc
end


function report_results(env, n, m_i, n_q, m_q, acc)
    printlnf("\nn: ", n)
    printlnf("----------------------------------------------------")
    for g ∈ 1:length(env.GG)
        K = env.GG[g]
        @printf(
            "%-23s #succ: %d avg_d: %7.2f avg_k: %6.2f  avg_c: %g\n",
            K.desc,
            acc[g, 3],
            ne(K.G)/n,
            acc[g, 1] / n_q, # average k
            acc[g, 2] / n_q  # average cost
        )
    end
    printlnf("----------------------------------------------------")

    show(env.T, allocations = false, compact = true)
    printlnf("")

    return 0
end


function compute_ground_truth(env, n, m_i, n_q, m_q, f_same = false)
    fln = comp_ground_truth_name(env, f_same)

    if (env.f_load && isfile(fln))
        bv = BVStream(fln)
        gt_I = decode(bv, Matrix{Int64})
        gt_D = decode(bv, Matrix{Float64})
        print_load_info(env, "Ground truth", fln)
        return gt_I, gt_D
    end

    top = min(100, n)
    gt_I = zeros(Int64, top, n_q)
    gt_D = zeros(Float64, top, n_q)
    n_q::Int = env.n_q
    Threads.@threads for i ∈ 1:n_q
        I, D = nn_search_brute_force_top(n, m_i, m_q[:, i], top)
        gt_I[:, i] = I
        gt_D[:, i] = D
    end

    bv = BVStream() |> gt_I |> gt_D
    create_dir_from_file(fln)
    Write(bv, fln)

    return gt_I, gt_D
end
