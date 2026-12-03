#!/usr/bin/env julia
# Phase 2 controlled screening against true Vamana (α = 1.0 -> 1.2, medoid entry).
#
# Usage:
#   julia --project=. -t auto scripts/screen_vamana.jl [dataset] [n] [R_list] \
#       [--out-dir DIR] [--no-cache] [--skip-setcover]
#
# Defaults: dataset="sift", n=100_000, R_list="8,20", out_dir="results"

using Printf
using Dates
using Random
using Graphs
using Distances
using DataStructures
using DataFrames
using CSV
using TimerOutputs

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
push!(LOAD_PATH, joinpath(@__DIR__, "..", "main"))

using AlgoParams
using BitStream
using Utils
using MetricSpace
using GraphSearch
using NNGlobal
using NNSearchGraph
using LoadSave
using Pruner
using Pruner.PDiskAnn
using Pruner.PBias
using Pruner.PSetCover
using Pruner.PHybrid
using DiskAnnBasic
using Cleaner
using Builders

include(joinpath(@__DIR__, "..", "main", "inputs.jl"))
include(joinpath(@__DIR__, "..", "main", "graph_search.jl"))
include(joinpath(@__DIR__, "..", "main", "testing.jl"))
include(joinpath(@__DIR__, "..", "main", "misc.jl"))

const SCREEN_WIDTHS = [1, 2, 4, 8, 10, 15, 20, 30, 40, 60, 80, 100, 150]

function parse_cli(args::Vector{String})
    dataset = "sift"
    n = 100_000
    R_list = [8, 20]
    out_dir = "results"
    no_cache = false
    skip_setcover = false

    pos_args = String[]
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--out-dir"
            i += 1
            out_dir = args[i]
        elseif a == "--no-cache"
            no_cache = true
        elseif a == "--skip-setcover"
            skip_setcover = true
        elseif startswith(a, "--")
            error("Unknown flag: $a")
        else
            push!(pos_args, a)
        end
        i += 1
    end

    if length(pos_args) >= 1
        dataset = pos_args[1]
    end
    if length(pos_args) >= 2
        n = parse(Int, replace(pos_args[2], "_" => ""))
    end
    if length(pos_args) >= 3
        R_list = [parse(Int, strip(s)) for s in split(pos_args[3], ",") if !isempty(strip(s))]
    end

    return dataset, n, R_list, out_dir, no_cache, skip_setcover
end

function load_dataset(env::NEnv, dataset::String, n::Int)
    if dataset == "sift"
        return input_sift(env, n)
    elseif dataset == "sift_small"
        return input_sift_small(env, n)
    elseif dataset == "deep"
        return input_deep1b(env, n)
    elseif dataset == "synth"
        rng = MersenneTwister(2026)
        dim = 64
        n_clusters = 32
        n_q = min(500, n)
        centers = randn(rng, Float32, dim, n_clusters) .* 2.0f0
        m_i = Matrix{Float32}(undef, dim, n)
        for j ∈ 1:n
            c = rand(rng, 1:n_clusters)
            m_i[:, j] .= centers[:, c] .+ randn(rng, Float32, dim) .* 0.85f0
        end
        m_q = Matrix{Float32}(undef, dim, n_q)
        for j ∈ 1:n_q
            c = rand(rng, 1:n_clusters)
            m_q[:, j] .= centers[:, c] .+ randn(rng, Float32, dim) .* 0.85f0
        end
        env.input_name = "synth_" * num2str_u(n)
        env.input_dir = "synth/" * num2str_u(n) * "/"
        return m_i, m_q
    else
        error("Unknown dataset '$dataset'. Supported: sift, sift_small, deep, synth")
    end
end

function interp_cost(pts::Vector{Tuple{Float64,Float64,Int}}, target::Float64)
    # pts is sorted by Width ascending: (recall, cost, width)
    for i ∈ 1:(length(pts)-1)
        r1, c1, _ = pts[i]
        r2, c2, _ = pts[i+1]
        if r1 <= target && r2 >= target && r2 > r1
            t = (target - r1) / (r2 - r1)
            return c1 + t * (c2 - c1)
        end
    end
    return nothing
end

fmt_cost(c) = c === nothing ? "N/A" : @sprintf("%.1f", c)

function make_graph(
    params::AlgParams,
    m::AbsFMS,
    n::Int,
    init_mode::Symbol,
    medoid::Int,
    name::String,
)
    G = if init_mode == :random
        generate_directed_random_graph(n, params.R)
    elseif init_mode == :empty
        DiGraph(n)
    else
        error("Unknown init_mode: $init_mode")
    end
    entry = medoid
    return NNGraph(params, m, n, G, name; entry = entry)
end

function run_clean_pass!(
    env::NEnv,
    K::NNGraph,
    cleaner::Cleaner.AbsCleaner,
    pr_pass::Pruner.AbsPruner;
    f_update_out::Bool = true,
)
    Cleaner.inner_clean(cleaner, K; pr = pr_pass, f_update_out = f_update_out)
end

function evaluate_and_record!(
    df::DataFrame,
    rows_meta::Dict{String,NamedTuple},
    env::NEnv,
    params::AlgParams,
    K::NNAbsGraph,
    build_sec::Float64,
    m_q::AbstractMatrix,
    gt_I,
    gt_D,
    dataset::String,
)
    QS = MPointsSpace(m_q)
    n_q = size(m_q, 2)
    max_deg = maximum(outdegree(K.G, v) for v ∈ 1:K.n)
    avg_deg = ne(K.G) / K.n
    rows_meta[K.desc] = (
        build_sec = build_sec,
        avg_deg = avg_deg,
        max_deg = max_deg,
    )

    for w ∈ SCREEN_WIDTHS
        res = test_graph(env, K, gt_I, gt_D, QS, n_q, w; f_aggressive = true)
        push!(
            df,
            (
                Dataset = dataset,
                n_input = env.n,
                n_query = n_q,
                Method = K.desc,
                R = params.R,
                L = params.L,
                alpha_init = params.α_init,
                alpha = params.α,
                BuildSec = round(build_sec, digits = 3),
                AvgDeg = round(avg_deg, digits = 3),
                MaxDeg = max_deg,
                Width = w,
                Recall1 = round(res.succ_rate, digits = 3),
                Recall10 = round(res.recall_10, digits = 3),
                AvgCost = round(res.avg_cost, digits = 3),
                AvgPay = round(res.avg_pay, digits = 5),
                Top100 = round(res.avg_top_100, digits = 3),
                Hostname = env.hostname,
                Timestamp = env.date_str,
            ),
        )
    end
end

function build_summary_markdown(
    df::DataFrame,
    dataset::String,
    n::Int,
    n_q::Int,
    R_list::Vector{Int},
)
    io = IOBuffer()
    println(io, "# Phase 2 Vamana Screening Summary")
    println(io)
    println(io, "- **Dataset:** `$dataset` (`n = $n`, `n_q = $n_q`)")
    println(io, "- **Schedule:** `α_init = 1.0 → α = 1.2`, `L = R + 40`, medoid entry")
    println(io, "- **Host:** `$(gethostname())` | **Time:** `$(Dates.now())`")
    println(io)

    for R_val ∈ R_list
        sub = filter(r -> r.R == R_val, df)
        isempty(sub) && continue

        println(io, "## R = $R_val (L = $(R_val + 40))")
        println(io)
        println(
            io,
            "| Method | AvgDeg | MaxDeg | Build(s) | W=1 R@1 | C@80% R@1 | C@90% R@1 | C@95% R@1 | C@90% R@10 | C@95% R@10 | Max R@1 / R@10 |",
        )
        println(
            io,
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        )

        methods = unique(sub.Method)
        entries = map(methods) do meth
            msub = sort(filter(r -> r.Method == meth, sub), :Width)
            pts1 = [(Float64(r.Recall1), Float64(r.AvgCost), Int(r.Width)) for r ∈ eachrow(msub)]
            pts10 = [(Float64(r.Recall10), Float64(r.AvgCost), Int(r.Width)) for r ∈ eachrow(msub)]

            c80_1 = interp_cost(pts1, 80.0)
            c90_1 = interp_cost(pts1, 90.0)
            c95_1 = interp_cost(pts1, 95.0)
            c90_10 = interp_cost(pts10, 90.0)
            c95_10 = interp_cost(pts10, 95.0)

            w1_r1 = msub[1, :Recall1]
            max_r1 = maximum(msub.Recall1)
            max_r10 = maximum(msub.Recall10)
            avg_deg = msub[1, :AvgDeg]
            max_deg = msub[1, :MaxDeg]
            bsec = msub[1, :BuildSec]
            sort_key = c90_10 !== nothing ? c90_10 : (c90_1 !== nothing ? c90_1 : 1e9)
            (
                sort_key = sort_key,
                meth = meth,
                avg_deg = avg_deg,
                max_deg = max_deg,
                bsec = bsec,
                w1_r1 = w1_r1,
                c80_1 = c80_1,
                c90_1 = c90_1,
                c95_1 = c95_1,
                c90_10 = c90_10,
                c95_10 = c95_10,
                max_r1 = max_r1,
                max_r10 = max_r10,
            )
        end

        sort!(entries, by = e -> (e.sort_key, -e.max_r10))
        for e ∈ entries
            println(
                io,
                "| `$(e.meth)` | $(@sprintf("%.2f", e.avg_deg)) | $(e.max_deg) | $(@sprintf("%.1f", e.bsec)) | $(@sprintf("%.2f%%", e.w1_r1)) | $(fmt_cost(e.c80_1)) | $(fmt_cost(e.c90_1)) | $(fmt_cost(e.c95_1)) | $(fmt_cost(e.c90_10)) | $(fmt_cost(e.c95_10)) | $(@sprintf("%.1f%% / %.1f%%", e.max_r1, e.max_r10)) |",
            )
        end
        println(io)
    end

    return String(take!(io))
end

function main()
    dataset, n_req, R_list, out_dir, no_cache, skip_setcover = parse_cli(ARGS)
    printlnf("=== Phase 2 Vamana Screening ===")
    printlnf("Dataset: $dataset | n: $n_req | R_list: $R_list | threads: $(Threads.nthreads())")

    env = env_init()
    env.f_load = !no_cache && (dataset != "synth")
    env.f_save = !no_cache && (dataset != "synth")

    m_i, m_q = load_dataset(env, dataset, n_req)
    n = size(m_i, 2)
    dim = size(m_i, 1)
    n_q = size(m_q, 2)
    env.n = n
    env.n_q = n_q
    env.dim = dim

    printlnf("Loaded: n=$n, dim=$dim, n_q=$n_q")

    PS = MPointsSpace(m_i, n)
    t_med = time()
    medoid = compute_medoid(PS)
    printlnf("Medoid: $medoid (in $(round(time() - t_med, digits=2))s)")

    gt_I, gt_D = compute_ground_truth(env, n, m_i, n_q, m_q, false)
    I_gp, D_gp = greedy_permutation(env, m_i, n, m_q)

    df = DataFrame()
    rows_meta = Dict{String,NamedTuple}()

    for R ∈ R_list
        printlnf("\n----------------------------------------------------")
        printlnf("Running screening for R = $R, L = $(R + 40)")
        printlnf("----------------------------------------------------")

        params = AlgParams(
            α_init = 1.0,
            α = 1.2,
            β = 1.2,
            L = R + 40,
            R = R,
            R_clean = R + 3,
            n = n,
            ub_max_degree = R * 10,
        )

        pr_da = PrunerDA(params.α, params.R, params.R_clean, params.L)

        # 1. True Vamana baseline (random init, c1 and c2)
        Random.seed!(42)
        t0 = time()
        K1 = make_graph(params, PS, n, :random, medoid, "01_vamana_rand_c1")
        cl1 = CleanerInfo(pr_da, params.L, n)
        run_clean_pass!(env, K1, cl1, with_alpha(pr_da, params.α_init))
        t_c1 = time() - t0
        evaluate_and_record!(df, rows_meta, env, params, K1, t_c1, m_q, gt_I, gt_D, dataset)

        K1_c2 = copy_graph(K1)
        set!(K1_c2, "01_vamana_rand_c2", "01_vamana_rand_c2")
        t1 = time()
        run_clean_pass!(env, K1_c2, cl1, with_alpha(pr_da, params.α))
        t_c2 = t_c1 + (time() - t1)
        evaluate_and_record!(df, rows_meta, env, params, K1_c2, t_c2, m_q, gt_I, gt_D, dataset)

        # 2. Empty init + random cleaning order (c1 and c2)
        Random.seed!(42)
        t0 = time()
        K2 = make_graph(params, PS, n, :empty, medoid, "02_vamana_empty_rand_c1")
        run_clean_pass!(env, K2, cl1, with_alpha(pr_da, params.α_init))
        t_c1 = time() - t0
        evaluate_and_record!(df, rows_meta, env, params, K2, t_c1, m_q, gt_I, gt_D, dataset)

        K2_c2 = copy_graph(K2)
        set!(K2_c2, "02_vamana_empty_rand_c2", "02_vamana_empty_rand_c2")
        t1 = time()
        run_clean_pass!(env, K2_c2, cl1, with_alpha(pr_da, params.α))
        t_c2 = t_c1 + (time() - t1)
        evaluate_and_record!(df, rows_meta, env, params, K2_c2, t_c2, m_q, gt_I, gt_D, dataset)

        # 3. Empty init + greedy-permutation order (CleanerPerm, c1 and c2)
        Random.seed!(42)
        t0 = time()
        K3 = make_graph(params, PS, n, :empty, medoid, "03_vamana_empty_gperm_c1")
        cl_gp = CleanerPerm(pr_da, params.L, n, I_gp, "G")
        run_clean_pass!(env, K3, cl_gp, with_alpha(pr_da, params.α_init))
        t_c1 = time() - t0
        evaluate_and_record!(df, rows_meta, env, params, K3, t_c1, m_q, gt_I, gt_D, dataset)

        K3_c2 = copy_graph(K3)
        set!(K3_c2, "03_vamana_empty_gperm_c2", "03_vamana_empty_gperm_c2")
        t1 = time()
        run_clean_pass!(env, K3_c2, cl_gp, with_alpha(pr_da, params.α))
        t_c2 = t_c1 + (time() - t1)
        evaluate_and_record!(df, rows_meta, env, params, K3_c2, t_c2, m_q, gt_I, gt_D, dataset)

        # 4. Random init + greedy-permutation order (CleanerPerm, c2)
        Random.seed!(42)
        t0 = time()
        K4 = make_graph(params, PS, n, :random, medoid, "04_vamana_rand_gperm_c2")
        run_clean_pass!(env, K4, cl_gp, with_alpha(pr_da, params.α_init))
        run_clean_pass!(env, K4, cl_gp, with_alpha(pr_da, params.α))
        evaluate_and_record!(df, rows_meta, env, params, K4, time() - t0, m_q, gt_I, gt_D, dataset)

        # 5. Greedy-permutation DAG init + 2 passes true Vamana cleaning
        Random.seed!(42)
        t0 = time()
        m_perm = PermutMetric(PS, I_gp)
        K5 = NNGraph(params, m_perm, n, DiGraph(n), "05_grd_dag_init_c2"; entry = 1)
        ws_dag = SearchWorkspace(n)
        for i ∈ 2:n
            result, _ = find_k_lowest_f(K5.G, 1, 2 * params.L, j -> dist(m_perm, i, j); ws = ws_dag)
            r_min = minimum(x[2] for x ∈ result)
            V = Set{Int}(x[1] for x ∈ result if x[2] <= 1.6 * r_min)
            out = DiskAnnBasic.robust_prune_only(m_perm, i, V, params.α, params.R)
            if isempty(out) && !isempty(result)
                push!(out, result[1][1])
            end
            add_edges!(K5.G, out, i)
        end
        K5.entry = compute_medoid(m_perm)
        DiskAnnBasic.clean(env, K5; α = params.α_init, f_update_out = true)
        DiskAnnBasic.clean(env, K5; α = params.α, f_update_out = true)
        evaluate_and_record!(df, rows_meta, env, params, K5, time() - t0, m_q, gt_I, gt_D, dataset)

        # 6. Fixed PrunerBias (:sum and :ratio)
        for mode ∈ (:sum, :ratio)
            Random.seed!(42)
            t0 = time()
            mname = mode == :sum ? "06_pbias_sum_rand_c2" : "06_pbias_ratio_rand_c2"
            K6 = make_graph(params, PS, n, :random, medoid, mname)
            pr_b = PrunerBias(medoid, params.α, params.R, params.R_clean, params.L, mode)
            cl_b = CleanerInfo(pr_b, params.L, n)
            run_clean_pass!(env, K6, cl_b, with_alpha(pr_b, params.α_init))
            run_clean_pass!(env, K6, cl_b, with_alpha(pr_b, params.α))
            evaluate_and_record!(df, rows_meta, env, params, K6, time() - t0, m_q, gt_I, gt_D, dataset)
        end

        # 7a. Hybrid angular + Vamana pruner
        Random.seed!(42)
        t0 = time()
        K7a = make_graph(params, PS, n, :random, medoid, "07_hybrid_ang_da_c2")
        pr_h = PrunerHybrid(params.α, params.R, params.R_clean, params.L)
        cl_h = CleanerInfo(pr_h, params.L, n)
        run_clean_pass!(env, K7a, cl_h, with_alpha(pr_h, params.α_init))
        run_clean_pass!(env, K7a, cl_h, with_alpha(pr_h, params.α))
        evaluate_and_record!(df, rows_meta, env, params, K7a, time() - t0, m_q, gt_I, gt_D, dataset)

        # 7b. Pass 1 PrunerAngular -> Pass 2 PrunerDA
        Random.seed!(42)
        t0 = time()
        K7b = make_graph(params, PS, n, :random, medoid, "07_ang1_da2_c2")
        pr_ang = PrunerAngular(params.R, params.R_clean, params.L, false)
        run_clean_pass!(env, K7b, CleanerInfo(pr_ang, params.L, n), pr_ang)
        run_clean_pass!(env, K7b, cl1, with_alpha(pr_da, params.α))
        evaluate_and_record!(df, rows_meta, env, params, K7b, time() - t0, m_q, gt_I, gt_D, dataset)

        # 8. Fixed PrunerSetCover
        if !skip_setcover
            Random.seed!(42)
            t0 = time()
            K8 = make_graph(params, PS, n, :random, medoid, "08_psetcover_rand_c2")
            pr_sc = PrunerSetCover(params.α, params.R, params.R_clean, params.L)
            cl_sc = CleanerInfo(pr_sc, params.L, n)
            run_clean_pass!(env, K8, cl_sc, with_alpha(pr_sc, params.α_init))
            run_clean_pass!(env, K8, cl_sc, with_alpha(pr_sc, params.α))
            evaluate_and_record!(df, rows_meta, env, params, K8, time() - t0, m_q, gt_I, gt_D, dataset)
        end

        # 9. Legacy reverse-only anchor (f_update_out = false, α = 2.0)
        Random.seed!(42)
        t0 = time()
        p_leg = deepcopy(params)
        p_leg.α_init = 2.0
        p_leg.α = 2.0
        K9 = make_graph(p_leg, PS, n, :random, medoid, "09_legacy_revonly_rand_c2")
        pr_leg = PrunerDA(2.0, params.R, params.R_clean, params.L)
        cl_leg = CleanerInfo(pr_leg, params.L, n)
        run_clean_pass!(env, K9, cl_leg, pr_leg; f_update_out = false)
        run_clean_pass!(env, K9, cl_leg, pr_leg; f_update_out = false)
        evaluate_and_record!(df, rows_meta, env, p_leg, K9, time() - t0, m_q, gt_I, gt_D, dataset)
    end

    mkpath(out_dir)
    csv_path = joinpath(out_dir, "screen_$(dataset)_$(n).csv")
    md_path = joinpath(out_dir, "screen_$(dataset)_$(n)_summary.md")

    CSV.write(csv_path, df)
    summary_md = build_summary_markdown(df, dataset, n, n_q, R_list)
    write(md_path, summary_md)

    printlnf("\n" * summary_md)
    printlnf("Saved CSV:     $csv_path")
    printlnf("Saved Summary: $md_path")
end

main()
