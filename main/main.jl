#! /bin/env julial

push!(LOAD_PATH, pwd() * "/src/")
push!(LOAD_PATH, pwd() * "/main/")

if isinteractive()
    using Revise
end

using Graphs
using Distances
using DataStructures
using Printf, Format
using Random
using Accessors


using BitStream


using Utils
using TimerOutputs
using DataFrames, CSV
using JSON
using Dates

#using AbbreviatedStackTraces
#using RelevanceStacktrace

using LoadSave
using NNGlobal
using NNSearchGraph
import DiskAnnBasic

using MetricSpace
using GraphSearch
using NNSearchGraph

using Builders
#import  Builders.GreedyNaive
#import  Builders.GreedySplitter
#import  Builders.DiskAnn

using Pruner
using Cleaner
#using  ErrorNav


include("inputs.jl")


#include( "utils.jl" )




# Include all module files
include("graph_search.jl")
include("graph_cleaning.jl")
include("testing.jl")
include("misc.jl")



###########################################################################
# Main entry point and orchestration

function build_graphs(
    env::NEnv,
    params::AlgParams,
    m_i::AbstractMatrix,
    m_q::AbstractMatrix,
    gt_I,
    gt_D,
)
    n = env.n
    n_q = env.n_q
    @assert(size(m_i, 1) == size(m_q, 1))
    d::Int = size(m_i, 1)
    @assert(0 < n <= size(m_i, 2))

    env.GG = Vector{NNGraph}()

    # load or Generate and compute greedy permutation
    I, D = greedy_permutation(env, m_i, n, m_q)

    build_graph(
        env,
        params,
        Builders.BGreedyNaive(0.8, I, D),
        m_i,
        "15_grd_naive",
        clean = 2,
    )


    function build_disk_ann_graphs(pr, extra_cleans = 2)
        begin
            CI = CleanerInfo(pr, params.L, n)

            begin
                nda = Builders.BDiskAnn(
                    params.α,
                    params.R,
                    params.R_clean,
                    params.L,
                    Builders.DiskAnn.GInitEmpty,
                    CI,
                )
                Builders.build_graph(
                    env,
                    params,
                    nda,
                    m_i,
                    "02_da_empty_";
                    clean = extra_cleans,
                )
            end
            begin
                CLGreedyPermut = CleanerPerm(pr, params.L, n, I, "G")
                nda_g_permut = Builders.BDiskAnn(
                    params.α,
                    params.R,
                    params.R_clean,
                    params.L,
                    Builders.DiskAnn.GInitEmpty,
                    CLGreedyPermut,
                )
                Builders.build_graph(
                    env,
                    params,
                    nda_g_permut,
                    m_i,
                    "03_da_empty_gprmt_";
                    clean = 2,
                )
            end
        end
        begin
            CI = CleanerInfo(pr, params.L, n)
            begin
                nda = Builders.BDiskAnn(
                    params.α,
                    params.R,
                    params.R_clean,
                    params.L,
                    Builders.DiskAnn.GInitRandom,
                    CI,
                )
                Builders.build_graph(env, params, nda, m_i, "04_da_rnd_init_"; clean = 2)
            end
            begin
                CLGreedyPermut = CleanerPerm(pr, params.L, n, I, "G")
                nda_g_permut = Builders.BDiskAnn(
                    params.α,
                    params.R,
                    params.R_clean,
                    params.L,
                    Builders.DiskAnn.GInitRandom,
                    CLGreedyPermut,
                )
                # DANN + Random graph init + clean using greedy permutation
                Builders.build_graph(
                    env,
                    params,
                    nda_g_permut,
                    m_i,
                    "05_dann_ri_cg_";
                    clean = 2,
                )
            end
        end
    end

    begin
        pruner_angular = PrunerAngular(params.R, params.R_clean, params.L)
        build_disk_ann_graphs(pruner_angular)
    end
    begin
        pruner_da = Pruner.PDiskAnn.PrunerDA(params.α, params.R, params.R_clean, params.L)
        build_disk_ann_graphs(pruner_da, 5)
    end
    begin
        pruner_set_cover =
            Pruner.PSetCover.PrunerSetCover(params.α, params.R, params.R_clean, params.L)
        build_disk_ann_graphs(pruner_set_cover)
    end

    begin
        pruner_bias =
            Pruner.PBias.PrunerBias(1, params.α, params.R, params.R_clean, params.L)
        build_disk_ann_graphs(pruner_bias)
    end

    begin
        angular = Builders.BAngular(I)
        Builders.build_graph(env, params, angular, m_i, "06_angular_"; clean = 2)
        #build_angular_graph( env, m_i, I, 6 ) 
    end

    begin
        sfi_ = Builders.BSelfFixInc(2.4)
        Builders.build_graph(env, params, sfi_, m_i, "07_SFixInc"; clean = 2)
    end

    # Pure disk-ann
    begin
        dann = Builders.BDiskAnnExt(T = env.T, R = params.R, L = params.L, n = env.n)
        Builders.build_graph(env, params, dann, m_i, "08_DAPure"; clean = 10)
    end

    # hop version
    begin
        dann_hop = Builders.BDiskAnnExt(
            f_hop_clean = true,
            T = env.T,
            R = params.R,
            L = params.L,
            n = env.n,
        )
        Builders.build_graph(env, params, dann_hop, m_i, "09_DAHop"; clean = 2)
    end

    begin
        info = Builders.BGreedyGraphInc(I, D, 1.8)
        build_graph(env, params, info, m_i, "10_grd_inc_naive", clean = 2)
    end

    Builders.build_graph(
        env,
        params,
        Builders.BGreedyGraphInc(I, D, 1.6),
        m_i,
        "10_GrdGInc";
        clean = 2,
    )

    #begin
    #    info = Builders.BIncGraph( factor = 1.1, f_prune = true )
    #    Builders.build_graph( env, info, m_i, "11_GIncP"; clean = 2 )
    #end
    begin
        info = Builders.BIncGraph(factor = 1.2, f_prune = true)
        Builders.build_graph(env, params, info, m_i, "12_GIncP"; clean = 2)
    end
    begin
        info = Builders.BIncGraph(
            factor = 1.2,
            f_prune = true,
            f_hop_add = true,
            f_path_all = true,
        )
        Builders.build_graph(env, params, info, m_i, "13_XInc"; clean = 2)
    end
    begin
        info = Builders.BIncGraph(
            factor = 1.2,
            f_prune = true,
            f_hop_add = true,
            f_shortcut = true,
        )
        Builders.build_graph(env, params, info, m_i, "14_HInc"; clean = 2)
    end

    #############################################################
end



function read_input(env, _args::Vector{String}, input_name::String = "fast", _n::Int = 0)
    println("reading_input 2")
    args = deepcopy(_args)
    if length(args) == 0
        push!(args, input_name)
    end
    if length(args) == 2
        _n = parse(Int, replace(args[2], "_" => ""))
    end

    @assert(length(args) > 0)
    if args[1] == "fast"
        n = _n > 0 ? _n : 100
        m_i, m_q = input_random(env, n, 10, 40)
        return m_i, m_q
    end
    if args[1] == "rand"
        n = _n > 0 ? _n : 2000
        m_i, m_q = input_random(env, n, 50, 20)
        return m_i, m_q
    end
    if args[1] == "rand2d"
        n = _n > 0 ? _n : 2000
        println("nn: ", n)
        m_i, m_q = input_random(env, n, n, 2)
        println(size(m_i))
        return m_i, m_q
    end
    if args[1] == "sift_small"
        m_i, m_q = input_sift_small(env, _n)
        return m_i, m_q
    end
    if args[1] == "sift"
        m_i, m_q = input_sift(env, _n)
        return m_i, m_q
    end
    if args[1] == "deep"
        m_i, m_q = input_deep1b(env, _n)
        return m_i, m_q
    end

    @assert(false)
end


###########################################################################
###########################################################################
###########################################################################

# On SIFT1M parameters DiskANN paper used:
# R=70
# L=125
# C=3000 (caching parameter?)
# α = 2

function flatten_dict(d::Dict, prefix = "", separator = ".")
    items = Dict{String,Any}()
    for (k, v) in d
        new_key = isempty(prefix) ? string(k) : prefix * separator * string(k)
        if v isa Dict
            merge!(items, flatten_dict(v, new_key, separator))
        else
            items[new_key] = v
        end
    end
    return items
end

function json_update(_new_data, file_path = "results/timings.jsonl")
    d_flat = flatten_dict(_new_data)
    sorted_d_flat = SortedDict(d_flat)

    open(file_path, "a") do io
        JSON.print(io, sorted_d_flat, 2)
        write(io, "\n")
    end
end


function main_args(args)
    printlnf("Starting...")

    env = env_init()

    printlnf("Reading input")

    _n = 0

    input_name::String = "Invalid"
    #nput_name = "fast"   #  For testing only    
    #input_name = "sift_small"
    #input_name = "sift"; _n = 250_000
    #input_name = "sift"; _n = 500_000
    input_name = "sift"
    _n = 127 #1_000_000

    #    input_name = "sift"; _n = 600
    #    input_name = "sift"; _n=10_000
    #    input_name = "sift"; _n=100#
    #    input_name = "sift"; _n=10_000
    #    input_name = "sift"; _n=300 #_000
    #input_name = "sift"; _n=400_000

    #input_name = "rand2d"; _n=200_000
    #input_name = "rand2d"; _n=211
    #    input_name = "rand2d"; _n=10_000

    # If following flag is true, then the query set is the input set.
    # Lets try to query the original points, why not? 🙂 
    f_test_on_input::Bool = false


    ###############################################################
    ###############################################################
    ###############################################################
    # Real code starts here...

    println("_n: ", _n)
    @timeit env.T "Reading input" begin
        m_i, m_q = read_input(env, args, input_name, _n)
    end
    println("Type of m_i: ", typeof(m_i))
    println("Type of m_q: ", typeof(m_q))
    printlnf("Reading done")

    @assert(size(m_i, 1) == size(m_q, 1))

    dim = size(m_i, 1)
    n = size(m_i, 2)
    println("n: ", n)


    dim_q = size(m_q, 1)
    n_q = size(m_q, 2)

    if (dim != dim_q)
        printlnf("Dimensions of data and queries, do not match!")
        exit(-1)
    end

    if f_test_on_input
        m_q = m_i
        n_q = n
    end

    printlnf("dim : ", dim)
    printlnf("n    : ", format(n, commas = true))
    printlnf("n_Q  : ", format(n_q, commas = true))

    #    exit( -1 )

    params = AlgParams()
    params.α_init = 1.0
    params.α = 1.2
    params.β = 1.2
    params.R = 20
    params.L = 60
    params.R_clean = params.R + 3
    params.ub_max_degree = params.R * 10
    params.n = n

    env.init_graph = EmptyDiGraph
    env.n = n
    env.n_q = n_q
    env.dim = dim

    gt_I, gt_D = compute_ground_truth(env, n, m_i, n_q, m_q, f_test_on_input)
    println(typeof(gt_I))

    build_graphs(env, params, m_i, m_q, gt_I, gt_D)

    printlnf("\n\nQUERY TEST Starting...\n\n")

    mkpath("results/")
    filename_results = "results/experiment.csv"

    df = DataFrame()
    if isfile(filename_results)
        df = CSV.read(filename_results, DataFrame)
    end

    k_values = [1, 2, 4, 10, 20, 25, 30, 40, 50, 75, 100, 160]
    # Add other k values you want to test to the array above.

    for k in k_values
        query_testing_recall_rate(df, env, params, n_q, m_q, gt_I, gt_D, k)
    end

    CSV.write(filename_results, df)

    println("Experiments results saved in : ", filename_results)
    printlnf("----------------------------------------------------")

    show(env.T, allocations = false, compact = true)

    timer_dict = TimerOutputs.todict(env.T)
    timer_dict["Date"] = string(Dates.now())
    timer_dict["Input"] = string(input_name)
    timer_dict["N_items"] = string(env.n)
    timer_dict["N_queries"] = string(n_q)
    timer_dict["Host"] = gethostname()

    json_update(timer_dict, "results/timing.jsonl")

    printlnf("")
    dump_env(env)

    return 0
end

function main_empty()
    main_args(String[])
end

function (@main)(args)
    return main_args(args)
end

if isinteractive()
    main_empty()
end
