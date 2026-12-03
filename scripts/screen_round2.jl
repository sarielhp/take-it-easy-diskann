#!/usr/bin/env julia
# Stage 1 Round-2 controlled screening:
# Tests the 4 Phase-2 winners + combinations at optimal α=1.0->1.0 (R=20)
# and standard DiskANN α=1.0->1.2 (R=48).
#
# Usage:
#   JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
#     julia --project=. -t 1 scripts/screen_round2.jl <dataset> <n> \
#       --regime <r20_a10|r48_a12|both> [--data-dir DIR] [--saves-dir DIR] \
#       [--out-dir DIR] [--no-cache] [--skip-setcover-r48]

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
    regime = "both"
    data_dir = "/tmp/sariel/disk_ann/data"
    saves_dir = "/tmp/sariel/disk_ann/saves"
    out_dir = "results"
    no_cache = false
    skip_setcover_r48 = false

    pos_args = String[]
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--regime"
            i += 1
            regime = args[i]
        elseif a == "--data-dir"
            i += 1
            data_dir = args[i]
        elseif a == "--saves-dir"
            i += 1
            saves_dir = args[i]
        elseif a == "--out-dir"
            i += 1
            out_dir = args[i]
        elseif a == "--no-cache"
            no_cache = true
        elseif a == "--skip-setcover-r48"
            skip_setcover_r48 = true
        elseif startswith(a, "--")
            error("Unknown flag: $a")
        else
            push!(pos_args, a)
        end
        i += 1
    end

    length(pos_args) >= 1 && (dataset = pos_args[1])
    length(pos_args) >= 2 && (n = parse(Int, replace(pos_args[2], "_" => "")))

    return dataset, n, regime, data_dir, saves_dir, out_dir, no_cache, skip_setcover_r48
end

function load_dataset(env::NEnv, dataset::String, n::Int)
    ddir = endswith(env.data_dir, "/") ? env.data_dir : env.data_dir * "/"
    if dataset == "sift"
        basedir = ddir * "sift/"
        m_i = read_fvecs(basedir * "base.fvecs", n)
        actual_n = size(m_i, 2)
        env.input_name = "sift_" * num2str_u(actual_n)
        env.input_dir = "sift/" * num2str_u(actual_n) * "/"
        m_q = read_fvecs(basedir * "query.fvecs")
        return m_i, m_q
    elseif dataset == "deep"
        basedir = ddir * "deep1b/"
        m_i = read_fbin_n(basedir * "base.10M.fbin", n)
        m_q = read_fbin_n(basedir * "query.public.10K.fbin")
        actual_n = size(m_i, 2)
        env.input_name = "deep1b_" * num2str_u(actual_n)
        env.input_dir = "deep1b/" * num2str_u(actual_n) * "/"
        return m_i, m_q
    elseif dataset == "glove"
        basedir = ddir * "glove/"
        m_i = read_fvecs(basedir * "base.fvecs", n)
        actual_n = size(m_i, 2)
        env.input_name = "glove_" * num2str_u(actual_n)
        env.input_dir = "glove/" * num2str_u(actual_n) * "/"
        m_q = read_fvecs(basedir * "query.fvecs")
        return m_i, m_q
    elseif dataset == "synth"
        rng = MersenneTwister(2026)
        dim = 64
        n_clusters = 16
        n_q = min(300, n)
        centers = randn(rng, Float32, dim, n_clusters) .* 1.5f0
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
        error("Unknown dataset '$dataset'. Supported: sift, deep, glove, synth")
    end
end

function interp_cost(pts::Vector{Tuple{Float64,Float64,Int}}, target::Float64)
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
    G = init_mode == :random ? generate_directed_random_graph(n, params.R) : DiGraph(n)
    return NNGraph(params, m, n, G, name; entry = medoid)
end

function evaluate_and_record!(
    df::DataFrame,
    env::NEnv,
    params::AlgParams,
    K::NNAbsGraph,
    build_sec::Float64,
    m_q::AbstractMatrix,
    gt_I,
    gt_D,
    dataset::String,
    regime_name::String,
)
    QS = MPointsSpace(m_q)
    n_q = size(m_q, 2)
    max_deg = maximum(outdegree(K.G, v) for v ∈ 1:K.n)
    avg_deg = ne(K.G) / K.n

    for w ∈ SCREEN_WIDTHS
        res = test_graph(env, K, gt_I, gt_D, QS, n_q, w; f_aggressive = true)
        push!(
            df,
            (
                Dataset = dataset,
                Regime = regime_name,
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
    printlnf(
        @sprintf(
            "  %-28s deg=%5.2f max=%d build=%6.1fs",
            K.desc,
            avg_deg,
            max_deg,
            build_sec
        )
    )
end

function build_summary_markdown(
    df::DataFrame,
    dataset::String,
    n::Int,
    n_q::Int,
    regimes::Vector{NamedTuple{(:name, :R, :L, :α_init, :α),Tuple{String,Int,Int,Float64,Float64}}},
)
    io = IOBuffer()
    println(io, "# Stage 1 Round-2 Screening Summary")
    println(io)
    println(io, "- **Dataset:** `$dataset` (`n = $n`, `n_q = $n_q`)")
    println(io, "- **Host:** `$(gethostname())` | **Threads:** `$(Threads.nthreads())` | **Time:** `$(Dates.now())`")
    println(io)

    for reg ∈ regimes
        sub = filter(r -> r.Regime == reg.name, df)
        isempty(sub) && continue

        base_sub = sort(filter(r -> r.Method == "01_vamana_rand_c2", sub), :Width)
        base_r10_95 = isempty(base_sub) ? nothing :
            interp_cost([(Float64(r.Recall10), Float64(r.AvgCost), Int(r.Width)) for r ∈ eachrow(base_sub)], 95.0)

        println(io, "## $(reg.name): R = $(reg.R), L = $(reg.L), α = $(reg.α_init) → $(reg.α)")
        println(io)
        println(
            io,
            "| Method | AvgDeg | Build(s) | W=1 R@1 | C@90% R@1 | C@95% R@1 | C@98% R@1 | C@90% R@10 | C@95% R@10 | dR10@95 | Max R@1 / R@10 |",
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

            c90_1 = interp_cost(pts1, 90.0)
            c95_1 = interp_cost(pts1, 95.0)
            c98_1 = interp_cost(pts1, 98.0)
            c90_10 = interp_cost(pts10, 90.0)
            c95_10 = interp_cost(pts10, 95.0)

            w1_r1 = msub[1, :Recall1]
            max_r1 = maximum(msub.Recall1)
            max_r10 = maximum(msub.Recall10)
            avg_deg = msub[1, :AvgDeg]
            bsec = msub[1, :BuildSec]
            sort_key = c95_10 !== nothing ? c95_10 : (c90_10 !== nothing ? c90_10 : 1e9)
            delta = (c95_10 !== nothing && base_r10_95 !== nothing) ?
                @sprintf("%+.1f%%", 100.0 * (c95_10 - base_r10_95) / base_r10_95) : "N/A"
            (
                sort_key = sort_key,
                meth = meth,
                avg_deg = avg_deg,
                bsec = bsec,
                w1_r1 = w1_r1,
                c90_1 = c90_1,
                c95_1 = c95_1,
                c98_1 = c98_1,
                c90_10 = c90_10,
                c95_10 = c95_10,
                delta = delta,
                max_r1 = max_r1,
                max_r10 = max_r10,
            )
        end

        sort!(entries, by = e -> (e.sort_key, -e.max_r10))
        for e ∈ entries
            println(
                io,
                "| `$(e.meth)` | $(@sprintf("%.2f", e.avg_deg)) | $(@sprintf("%.1f", e.bsec)) | $(@sprintf("%.2f%%", e.w1_r1)) | $(fmt_cost(e.c90_1)) | $(fmt_cost(e.c95_1)) | $(fmt_cost(e.c98_1)) | $(fmt_cost(e.c90_10)) | $(fmt_cost(e.c95_10)) | $(e.delta) | $(@sprintf("%.1f%% / %.1f%%", e.max_r1, e.max_r10)) |",
            )
        end
        println(io)
    end

    return String(take!(io))
end

function run_two_pass!(
    df::DataFrame,
    env::NEnv,
    params::AlgParams,
    PS::AbsFMS,
    n::Int,
    medoid::Int,
    init_mode::Symbol,
    cleaner::Cleaner.AbsCleaner,
    pr_base::Pruner.AbsPruner,
    name_c1::Union{Nothing,String},
    name_c2::String,
    m_q::AbstractMatrix,
    gt_I,
    gt_D,
    dataset::String,
    regime_name::String,
)
    Random.seed!(42)
    t0 = time()
    K = make_graph(params, PS, n, init_mode, medoid, name_c1 === nothing ? name_c2 : name_c1)
    Cleaner.inner_clean(cleaner, K; pr = with_alpha(pr_base, params.α_init))
    t_c1 = time() - t0
    if name_c1 !== nothing
        evaluate_and_record!(df, env, params, K, t_c1, m_q, gt_I, gt_D, dataset, regime_name)
    end

    K2 = name_c1 === nothing ? K : copy_graph(K)
    set!(K2, name_c2, name_c2)
    t1 = time()
    Cleaner.inner_clean(cleaner, K2; pr = with_alpha(pr_base, params.α))
    t_c2 = t_c1 + (time() - t1)
    evaluate_and_record!(df, env, params, K2, t_c2, m_q, gt_I, gt_D, dataset, regime_name)
end

function main()
    dataset, n_req, regime_arg, data_dir, saves_dir, out_dir, no_cache, skip_setcover_r48 =
        parse_cli(ARGS)
    printlnf("=== Stage 1 Round-2 Screening ===")
    printlnf("Dataset: $dataset | n: $n_req | regime: $regime_arg | threads: $(Threads.nthreads())")

    env = env_init()
    env.data_dir = endswith(data_dir, "/") ? data_dir : data_dir * "/"
    env.saves_dir = endswith(saves_dir, "/") ? saves_dir : saves_dir * "/"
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
    printlnf("Medoid: $medoid ($(round(time() - t_med, digits=2))s)")

    gt_I, gt_D = compute_ground_truth(env, n, m_i, n_q, m_q, false)
    I_gp, _ = greedy_permutation(env, m_i, n, m_q)

    all_regimes = [
        (name = "r20_a10", R = 20, L = 60, α_init = 1.0, α = 1.0),
        (name = "r48_a12", R = 48, L = 88, α_init = 1.0, α = 1.2),
    ]
    regimes = if regime_arg == "both"
        all_regimes
    elseif regime_arg == "r20_a10"
        [all_regimes[1]]
    elseif regime_arg == "r48_a12"
        [all_regimes[2]]
    else
        error("Unknown regime: $regime_arg")
    end

    df = DataFrame()

    for reg ∈ regimes
        printlnf("\n====================================================")
        printlnf("Regime $(reg.name): R=$(reg.R), L=$(reg.L), α=$(reg.α_init)→$(reg.α)")
        printlnf("====================================================")

        params = AlgParams(
            α_init = reg.α_init,
            α = reg.α,
            β = 1.2,
            L = reg.L,
            R = reg.R,
            R_clean = reg.R + 3,
            n = n,
            ub_max_degree = reg.R * 10,
        )

        pr_da = PrunerDA(params.α, params.R, params.R_clean, params.L)
        pr_hyb = PrunerHybrid(params.α, params.R, params.R_clean, params.L)
        pr_sc = PrunerSetCover(params.α, params.R, params.R_clean, params.L)
        pr_bias = PrunerBias(medoid, params.α, params.R, params.R_clean, params.L, :sum)

        cl_rand_da = CleanerInfo(pr_da, params.L, n)
        cl_gp_da = CleanerPerm(pr_da, params.L, n, I_gp, "G")

        # 1. True Vamana baseline (random init)
        run_two_pass!(
            df, env, params, PS, n, medoid, :random, cl_rand_da, pr_da,
            "01_vamana_rand_c1", "01_vamana_rand_c2",
            m_q, gt_I, gt_D, dataset, reg.name,
        )

        # 2. Empty init + random cleaning order
        run_two_pass!(
            df, env, params, PS, n, medoid, :empty, cl_rand_da, pr_da,
            "02_vamana_empty_rand_c1", "02_vamana_empty_rand_c2",
            m_q, gt_I, gt_D, dataset, reg.name,
        )

        # 3. Empty init + greedy-permutation order (CleanerPerm)
        run_two_pass!(
            df, env, params, PS, n, medoid, :empty, cl_gp_da, pr_da,
            "03_vamana_empty_gperm_c1", "03_vamana_empty_gperm_c2",
            m_q, gt_I, gt_D, dataset, reg.name,
        )

        # 4. Hybrid angular + Vamana pruner (random init)
        run_two_pass!(
            df, env, params, PS, n, medoid, :random, CleanerInfo(pr_hyb, params.L, n), pr_hyb,
            nothing, "04_hybrid_rand_c2",
            m_q, gt_I, gt_D, dataset, reg.name,
        )

        # 5. Fixed PrunerSetCover (random init)
        if !(skip_setcover_r48 && reg.R >= 48)
            run_two_pass!(
                df, env, params, PS, n, medoid, :random, CleanerInfo(pr_sc, params.L, n), pr_sc,
                nothing, "05_psetcover_rand_c2",
                m_q, gt_I, gt_D, dataset, reg.name,
            )
        end

        # 6. Fixed PrunerBias :sum (random init)
        run_two_pass!(
            df, env, params, PS, n, medoid, :random, CleanerInfo(pr_bias, params.L, n), pr_bias,
            nothing, "06_pbias_sum_rand_c2",
            m_q, gt_I, gt_D, dataset, reg.name,
        )

        # 7. Combo: Empty init + greedy-perm + PrunerHybrid
        run_two_pass!(
            df, env, params, PS, n, medoid, :empty, CleanerPerm(pr_hyb, params.L, n, I_gp, "G"), pr_hyb,
            "07_combo_egperm_hybrid_c1", "07_combo_egperm_hybrid_c2",
            m_q, gt_I, gt_D, dataset, reg.name,
        )

        # 8. Combo: Empty init + greedy-perm + PrunerSetCover
        if !(skip_setcover_r48 && reg.R >= 48)
            run_two_pass!(
                df, env, params, PS, n, medoid, :empty, CleanerPerm(pr_sc, params.L, n, I_gp, "G"), pr_sc,
                "08_combo_egperm_psetcover_c1", "08_combo_egperm_psetcover_c2",
                m_q, gt_I, gt_D, dataset, reg.name,
            )
        end

        # 9. Combo: Empty init + greedy-perm + PrunerBias :sum
        run_two_pass!(
            df, env, params, PS, n, medoid, :empty, CleanerPerm(pr_bias, params.L, n, I_gp, "G"), pr_bias,
            nothing, "09_combo_egperm_pbias_c2",
            m_q, gt_I, gt_D, dataset, reg.name,
        )
    end

    mkpath(out_dir)
    csv_path = joinpath(out_dir, "round2_$(dataset)_$(n).csv")
    md_path = joinpath(out_dir, "round2_$(dataset)_$(n)_summary.md")

    CSV.write(csv_path, df)
    summary_md = build_summary_markdown(df, dataset, n, n_q, regimes)
    write(md_path, summary_md)

    printlnf("\n" * summary_md)
    printlnf("Saved CSV:     $csv_path")
    printlnf("Saved Summary: $md_path")
end

main()
