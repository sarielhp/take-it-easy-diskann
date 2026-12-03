using Test
using Random
using Graphs
using DataFrames
using Printf
using DataStructures
using TimerOutputs
using Distances

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))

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
include(joinpath(@__DIR__, "..", "main", "graph_cleaning.jl"))
include(joinpath(@__DIR__, "..", "main", "testing.jl"))
include(joinpath(@__DIR__, "..", "main", "misc.jl"))

@testset "DiskANN Devel Test Suite" begin

    @testset "BitStream Round-Trip" begin
        bv = BVStream()
        u_vals = UInt64[0, 1, 42, UInt64(1) << 63, typemax(UInt64)]
        for u in u_vals
            bv |> u
        end
        i_vec = Int64[1, 5, 100, 7]
        f_vec = Float64[1.5, -2.25, 0.0, 3.14159]
        f_mat = Float64[1.0 2.0; 3.0 4.0]
        i_mat = Int64[10 20; 30 40]

        g = DiGraph(5)
        add_edge!(g, 1, 3)
        add_edge!(g, 2, 5)
        add_edge!(g, 4, 1)

        bv |> i_vec |> f_vec |> f_mat |> i_mat |> g

        tmp_dir = "/tmp/sariel/disk_ann_test"
        mkpath(tmp_dir)
        tmp_file = joinpath(tmp_dir, "bitstream_test.bin")
        Write(bv, tmp_file)

        bv2 = BVStream(tmp_file)
        for u in u_vals
            # Decode via read_k_bits to test 64-bit unsigned high bit
            decoded_u = BitStream.read_k_bits(bv2.bits, bv2.pos, 64)
            bv2.pos += 64
            @test decoded_u == u
        end
        @test decode(bv2, Vector{Int64}) == i_vec
        @test decode(bv2, Vector{Float64}) == f_vec
        @test decode(bv2, Matrix{Float64}) == f_mat
        @test decode(bv2, Matrix{Int64}) == i_mat
        @test decode(bv2, DiGraph{Int64}) == g
    end

    @testset "Utils" begin
        @test is_power_of_four(1)
        @test !is_power_of_four(2)
        @test is_power_of_four(4)
        @test !is_power_of_four(8)
        @test is_power_of_four(16)
        @test !is_power_of_four(32)
        @test is_power_of_four(64)
        @test !is_power_of_four(0)
        @test !is_power_of_four(-4)

        g = DiGraph(5)
        add_edge!(g, 1, 2)
        add_edge!(g, 1, 3)
        set_out_edges!(g, 1, Set([3, 4, 5]))
        @test sort(collect(outneighbors(g, 1))) == [3, 4, 5]

        rg = generate_directed_random_graph(20, 4)
        @test nv(rg) == 20
        @test ne(rg) <= 80

        bt = generate_directed_binary_tree(15)
        @test nv(bt) == 15
    end

    @testset "MetricSpace & Medoid" begin
        Random.seed!(42)
        pts = randn(4, 30)
        ms = MPointsSpace(pts)

        # Brute-force 1-medoid under squared Euclidean distance to mean
        μ = vec(sum(pts, dims = 2) ./ 30)
        bf_med = argmin([sum((pts[:, j] .- μ) .^ 2) for j in 1:30])
        @test compute_medoid(ms) == bf_med

        I, D, _ = greedy_permutation_naive(ms, 30)
        @test sort(I) == collect(1:30)
        @test D[30] == 0.0
        @test D[1] >= D[15] >= D[30]

        vanity = collect(1.0:30.0)
        vanity_orig = copy(vanity)
        Iv, Dv, Nv = greedy_permutation_vanity(ms, vanity, 30)
        @test vanity == vanity_orig # caller vector not mutated
        @test sort(Iv) == collect(1:30)
        @test Dv[30] == 0.0
        @test all(Dv[1:29] .> 0.0)
    end

    @testset "GraphSearch & Workspace Equivalence" begin
        Random.seed!(123)
        pts = randn(6, 50)
        ms = MPointsSpace(pts)
        g = generate_directed_random_graph(50, 8)
        start_u = 17 # non-1 medoid entry

        ws = SearchWorkspace(50)
        for q in [1, 12, 25, 49]
            rs1, c1, v1 = find_k_lowest_f(g, start_u, 10, j -> dist(ms, j, q))
            rs2, c2, v2 = find_k_lowest_f(g, start_u, 10, j -> dist(ms, j, q); ws = ws)
            @test rs1 == rs2
            @test c1 == c2
            @test v1 == v2

            grs1, gc1, gv1, _, path1 =
                find_k_lowest_f_greedy(g, start_u, 10, j -> dist(ms, j, q); f_path = true)
            grs2, gc2, gv2, _, path2 = find_k_lowest_f_greedy(
                g,
                start_u,
                10,
                j -> dist(ms, j, q);
                f_path = true,
                ws = ws,
            )
            @test [x.vertex for x in grs1] == [x.vertex for x in grs2]
            @test gc1 == gc2
            @test gv1 == gv2
            @test path1 == path2
            @test path1[end][1] == start_u
        end
    end

    @testset "Pruners (DA, Bias, SetCover, Angular)" begin
        # 1. Asymmetric 1D/2D setup to test PBias vs PrunerDA
        # Base p at origin (0,0), src at (-10, 0).
        # Candidates: a at (-2, 0) [towards src!], b at (1.5, 0) [closer to p, away from src]
        pts = Float64[
            -10.0  0.0  -2.0  1.5  10.0;
              0.0  0.0   0.0  0.0   0.0
        ]
        ms = MPointsSpace(pts)
        params = AlgParams(α = 1.5, R = 1, R_clean = 2, L = 10, n = 5)
        K = NNGraph(params, ms, 5, DiGraph(5), "test"; entry = 1)

        pr_da = PrunerDA(1.5, 1, 2, 10)
        out_da = prune_in(pr_da, K, 2, Set([3, 4]))
        @test out_da == Set([4]) # closer to p (1.5 < 2.0)

        pr_bias = PrunerBias(1, 1.5, 1, 2, 10)
        out_bias = prune_in(pr_bias, K, 2, Set([3, 4]))
        # dist(src,3)+dist(p,3) = 8+2 = 10 < dist(src,4)+dist(p,4) = 11.5+1.5 = 13
        @test out_bias == Set([3])
        @test out_bias != out_da

        # 2. PSetCover: p at 0.0, v at 1.0, hub x at 1.4, cluster at 2.0..2.02, far at 10.0.
        # With α = 2.5:
        #   x covers v (1.0 / 0.4 = 2.5 >= 2.5) AND covers 2.0..2.02 (2.0 / 0.6 = 3.33 >= 2.5),
        #   whereas v does NOT cover 2.0..2.02 (2.0 / 1.0 = 2.0 < 2.5).
        pts_sc = Float64[
            0.0  1.0  1.4  2.0  2.01  2.02  10.0;
            0.0  0.0  0.0  0.0  0.0   0.0    0.0
        ]
        ms_sc = MPointsSpace(pts_sc)
        pr_sc = PrunerSetCover(2.5, 2, 3, 10)
        out_sc = prune_out(pr_sc, ms_sc, 1, Set([2, 3, 4, 5, 6, 7]))
        @test 3 in out_sc # hub selected over isolated closest point 2

        # 3. PrunerAngular
        Random.seed!(7)
        pts_ang = randn(4, 25)
        ms_ang = MPointsSpace(pts_ang)
        pr_ang = PrunerAngular(5, 7, 15, false)
        out_ang = prune_out(pr_ang, ms_ang, 1, Set(2:25))
        @test 1 <= length(out_ang) <= 5
        pr_ang_v = PrunerAngular(5, 7, 15, true)
        out_ang_v = prune_out(pr_ang_v, ms_ang, 1, Set(2:25))
        @test 1 <= length(out_ang_v) <= 5

        # 4. PrunerHybrid
        pr_hyb = PrunerHybrid(1.2, 6, 8, 15; k_ang = 2)
        out_hyb = prune_out(pr_hyb, ms_ang, 1, Set(2:25))
        @test 1 <= length(out_hyb) <= 6
        @test Pruner.with_alpha(pr_hyb, 1.0).α == 1.0
    end

    @testset "CleanerPerm & True Vamana (Random vs Empty Init)" begin
        Random.seed!(99)
        n = 200
        n_q = 40
        dim = 8
        m_i = randn(Float64, dim, n)
        m_q = randn(Float64, dim, n_q)

        env = env_init()
        env.f_load = false
        env.f_save = false
        env.n = n
        env.n_q = n_q
        env.dim = dim

        params = AlgParams(
            α = 1.2,
            α_init = 1.0,
            L = 30,
            R = 12,
            R_clean = 15,
            n = n,
            ub_max_degree = 120,
        )

        # Verify CleanerPerm returns CI.I
        perm = randperm(n)
        cp = CleanerPerm(PrunerDA(1.2, 12, 15, 30), 30, n, perm, "P")
        @test Cleaner.get_permutation(cp) === perm

        # Ground truth
        gt_I = zeros(Int64, 10, n_q)
        gt_D = zeros(Float64, 10, n_q)
        for i in 1:n_q
            I_q, D_q = nn_search_brute_force_top(n, m_i, m_q[:, i], 10)
            gt_I[:, i] = I_q
            gt_D[:, i] = D_q
        end
        QS = MPointsSpace(m_q)

        # Random init Vamana (2 passes: α=1.0 -> 1.2)
        pr_da = PrunerDA(params.α, params.R, params.R_clean, params.L)
        b_rand = Builders.DiskAnn.BDiskAnn(
            params.α,
            params.R,
            params.R_clean,
            params.L,
            Builders.DiskAnn.GInitRandom,
            CleanerInfo(pr_da, params.L, n),
        )
        Builders.build_graph(env, params, b_rand, m_i, "test_rand_"; clean = 2)
        K_rand = env.GG[end]
        @test maximum(outdegree(K_rand.G, v) for v in 1:n) <= params.R
        res_rand = test_graph(env, K_rand, gt_I, gt_D, QS, n_q, 20; f_aggressive = true)
        @test res_rand.succ_rate >= 90.0
        @test res_rand.recall_10 >= 90.0

        # Empty init Vamana with CleanerPerm (2 passes: α=1.0 -> 1.2)
        ms_i = MPointsSpace(m_i, n)
        I_gp, _, _ = greedy_permutation_naive(ms_i, n)
        b_empty = Builders.DiskAnn.BDiskAnn(
            params.α,
            params.R,
            params.R_clean,
            params.L,
            Builders.DiskAnn.GInitEmpty,
            CleanerPerm(pr_da, params.L, n, I_gp, "G"),
        )
        Builders.build_graph(env, params, b_empty, m_i, "test_empty_"; clean = 2)
        K_empty = env.GG[end]
        @test maximum(outdegree(K_empty.G, v) for v in 1:n) <= params.R
        res_empty = test_graph(env, K_empty, gt_I, gt_D, QS, n_q, 20; f_aggressive = true)
        @test res_empty.succ_rate >= 90.0
    end

    @testset "End-to-End Pipeline Smoke Test (No Disk Writes to data/)" begin
        Random.seed!(2026)
        n = 120
        n_q = 20
        dim = 10
        m_i = randn(Float64, dim, n)
        m_q = randn(Float64, dim, n_q)

        env = env_init()
        env.f_load = false
        env.f_save = false
        env.saves_dir = "/tmp/sariel/disk_ann_test/"
        env.input_name = "smoke"
        env.input_dir = "smoke/"
        env.n = n
        env.n_q = n_q
        env.dim = dim

        params = AlgParams(
            α = 1.2,
            α_init = 1.0,
            L = 25,
            R = 10,
            R_clean = 13,
            n = n,
            ub_max_degree = 100,
        )

        I_gp, D_gp, _ = greedy_permutation_naive(MPointsSpace(m_i, n), n)

        gt_I = zeros(Int64, 10, n_q)
        gt_D = zeros(Float64, 10, n_q)
        for i in 1:n_q
            I_q, D_q = nn_search_brute_force_top(n, m_i, m_q[:, i], 10)
            gt_I[:, i] = I_q
            gt_D[:, i] = D_q
        end

        Builders.build_graph(
            env,
            params,
            Builders.BDiskAnnExt(T = env.T, R = params.R, L = params.L, n = n),
            m_i,
            "smoke_da";
            clean = 2,
        )
        Builders.build_graph(
            env,
            params,
            Builders.BGreedyGraphInc(I_gp, D_gp, 1.6),
            m_i,
            "smoke_grd";
            clean = 2,
        )
        Builders.build_graph(
            env,
            params,
            Builders.BAngular(I_gp),
            m_i,
            "smoke_ang_";
            clean = 2,
        )

        df = DataFrame()
        out = query_testing_recall_rate(df, env, params, n_q, m_q, gt_I, gt_D, 15)
        @test length(out) >= 3
        @test nrow(df) >= 3
        @test hasproperty(df, :Recall10)

        # Float32 Recall@1 regression test (ensures sqrt(Float64(s)) vs Float32 euclidean matches)
        m_i32 = Float32.(m_i)
        m_q32 = Float32.(m_q)
        gt_I32 = zeros(Int64, 10, n_q)
        gt_D32 = zeros(Float64, 10, n_q)
        for i in 1:n_q
            I_q, D_q = nn_search_brute_force_top(n, m_i32, m_q32[:, i], 10)
            gt_I32[:, i] = I_q
            gt_D32[:, i] = D_q
        end
        env32 = env_init()
        env32.f_load = false
        env32.f_save = false
        env32.n = n
        env32.n_q = n_q
        env32.dim = dim
        Builders.build_graph(
            env32,
            params,
            Builders.BDiskAnnExt(T = env32.T, R = params.R, L = params.L, n = n),
            m_i32,
            "smoke32_da";
            clean = 2,
        )
        res32 = test_graph(env32, env32.GG[end], gt_I32, gt_D32, MPointsSpace(m_q32), n_q, 15; f_aggressive = true)
        @test res32.succ_rate > 80.0
    end
end
