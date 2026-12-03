### Global "environment" variables for the algorithm.

module NNGlobal

export NEnv, dump_env, EmptyDiGraph
export env_init, print_graphs_name

#####################################################################

import NNSearchGraph
using TimerOutputs
using Graphs
using Dates

@kwdef mutable struct NEnv
    dim::Int = 0
    n::Int = 0
    n_q::Int = 0

    f_load::Bool = true  # Load graph from file if exists
    f_save::Bool = true  # Save graph to file
    data_dir::String = "data/"
    input_name::String = "undef"
    input_dir::String = "undef"
    saves_dir::String = "saves/"

    hostname::String = ""
    date_str::String = ""

    T::Union{TimerOutput,Nothing} = TimerOutput()

    init_graph::Function = EmptyDiGraph
    GG::Vector{NNSearchGraph.NNAbsGraph} = Vector{NNSearchGraph.NNAbsGraph}()
end

function env_init()
    env = NEnv()
    env.hostname = gethostname()
    env.date_str = string(Dates.now())
    return env
end

function dump_env(env::NEnv)
    println("\n/================================================================")
    print(" n: ", env.n)
    print(" n_Q: ", env.n_q)
    print(" dim: ", env.dim)
    println(" input     : ", env.input_name)
    println(" input Dir : ", env.input_dir)

    println(" Data  dir: ", env.data_dir)
    println(" Saves dir: ", env.saves_dir)
    println(" Graphs stored : ", length(env.GG))
    println("\\================================================================\n")
end

function EmptyDiGraph(n::Int, ub_max_deg::Int)
    return DiGraph(n)
end

function print_graphs_name(env::NEnv, str)
    println("===================================================")
    for W ∈ env.GG
        if occursin(str, W.base_name)
            println(W.base_name)
        end
    end
    println("\\\\===================================================")
end

end
