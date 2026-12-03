module LoadSave

export comp_permutation_filename
export comp_ground_truth_name

export load_permutation, save_permutation

export load_graph_permutation_radii
export save_graph_permutation_radii

export load_graph_permutation
export save_graph_permutation

export load_graph
export save_graph

export load_input, save_input

export print_load_info

#################################################################

using NNGlobal
using Graphs
using NNSearchGraph
using Printf
using BitStream
using Utils
using JSON
using AlgoParams

function _params_to_dict(p::AlgParams)
    return Dict{String,Any}(
        "α" => p.α,
        "α_init" => p.α_init,
        "β" => p.β,
        "L" => p.L,
        "R" => p.R,
        "R_clean" => p.R_clean,
        "n" => p.n,
        "ring_factor" => p.ring_factor,
        "ub_max_degree" => p.ub_max_degree,
    )
end

function _dict_to_params(d, default::AlgParams)
    return AlgParams(
        α = Float64(get(d, "α", default.α)),
        α_init = Float64(get(d, "α_init", default.α_init)),
        β = Float64(get(d, "β", default.β)),
        L = Int(get(d, "L", default.L)),
        R = Int64(get(d, "R", default.R)),
        R_clean = Int64(get(d, "R_clean", default.R_clean)),
        n = Int(get(d, "n", default.n)),
        ring_factor = Float64(get(d, "ring_factor", default.ring_factor)),
        ub_max_degree = Int(get(d, "ub_max_degree", default.ub_max_degree)),
    )
end

function _write_meta(meta_path::String, params::AlgParams, entry::Int)
    open(meta_path, "w") do io
        JSON.print(io, Dict("params" => _params_to_dict(params), "entry" => entry))
    end
end

function _read_meta(meta_path::String, default_params::AlgParams)
    if !isfile(meta_path)
        return default_params, 1
    end
    raw = JSON.parsefile(meta_path)
    if haskey(raw, "params")
        p = _dict_to_params(raw["params"], default_params)
        ent = haskey(raw, "entry") ? Int(raw["entry"]) : 1
        return p, ent
    end
    p = _dict_to_params(raw, default_params)
    return p, 1
end

function load_graph_permutation_radii(env::NEnv, params::AlgParams, baseD::String)
    fln = comp_graph_perm_name(env, params, baseD)
    if (!env.f_load) || (!isfile(fln))
        return false, DiGraph{Int64}(), Vector{Int64}(), Vector{Float64}(), fln, params
    end

    loaded_params, _ = _read_meta(fln * ".json", params)

    bv = BVStream(fln)
    G = decode(bv, DiGraph{Int64})
    I = decode(bv, Vector{Int64})
    D = decode(bv, Vector{Float64})

    @assert(nv(G) == length(I) == length(D))
    print_load_info(env, baseD, fln)

    return true, G, I, D, fln, loaded_params
end

function save_graph_permutation_radii(
    env,
    params::AlgParams,
    G::DiGraph{Int64},
    I::Vector{Int64},
    D::Vector{Float64},
    baseD::String;
    entry::Int = 1,
)
    if !env.f_save
        return
    end
    fln = comp_graph_perm_name(env, params, baseD)
    create_dir_from_file(fln)
    @assert(nv(G) == length(I) == length(D))
    bv = BVStream() |> G |> I |> D
    Write(bv, fln)
    _write_meta(fln * ".json", params, entry)
end

function load_graph_permutation(env::NEnv, params::AlgParams, baseD::String)
    fln = comp_graph_perm_name(env, params, baseD)
    if (!env.f_load) || (!isfile(fln))
        return false, DiGraph{Int64}(), Vector{Int64}(), fln, params
    end

    bv = BVStream(fln)
    G = decode(bv, DiGraph{Int64})
    I = decode(bv, Vector{Int64})

    @assert(nv(G) == length(I))
    print_load_info(env, baseD, fln)

    loaded_params, _ = _read_meta(fln * ".json", params)

    return true, G, I, fln, loaded_params
end

function save_graph_permutation(
    env,
    params::AlgParams,
    G::DiGraph{Int64},
    I::Vector{Int64},
    baseD::String;
    entry::Int = 1,
)
    if !env.f_save
        return
    end
    fln = comp_graph_perm_name(env, params, baseD)
    create_dir_from_file(fln)
    @assert(nv(G) == length(I))
    bv = BVStream() |> G |> I
    Write(bv, fln)
    _write_meta(fln * ".json", params, entry)
end

function load_graph(env::NEnv, params::AlgParams, K::NNAbsGraph, L::Int = 0, R::Int = 0)::Bool
    comp_graph_name(env, params, K, L, R)
    if env.f_load && isfile(K.filename)
        loaded_params, entry = _read_meta(K.filename * ".json", params)
        K.params = loaded_params
        K.entry = entry
        print_load_info(env, K.base_name, K.filename)
        bv = BVStream(K.filename)
        K.G = decode(bv, DiGraph{Int64})

        @assert(nv(K.G) == env.n)
        return true
    end
    return false
end

function save_graph(env::NEnv, K::NNAbsGraph)
    if !env.f_save
        return
    end
    comp_graph_name(env, K.params, K)
    create_dir_from_file(K.filename)

    bv = BVStream()
    bv |> K.G
    Write(bv, K.filename)
    _write_meta(K.filename * ".json", K.params, K.entry)
end

function comp_permutation_filename(env::NEnv, baseD::String)
    return env.saves_dir *
           "permutation_" *
           env.input_name *
           "_n" *
           string(env.n) *
           "_" *
           baseD *
           ".bin"
end

function load_permutation(env::NEnv, baseD::String)
    fln = comp_permutation_filename(env, baseD)
    if env.f_load && isfile(fln)
        print_load_info(env, "GPermutation", fln)
        bv = BVStream(fln)
        I = decode(bv, Vector{Int64})
        R = decode(bv, Vector{Float64})

        return true, I, R
    end
    return false, Vector{Int64}(), Vector{Float64}()
end

function save_permutation(env, baseD::String, I::Vector{Int64}, R::Vector{Float64})
    if !env.f_save
        return
    end

    fln = comp_permutation_filename(env, baseD)
    create_dir_from_file(fln)
    bv = BVStream()
    bv |> I
    bv |> R
    Write(bv, fln)
end

function load_input(env)
    fln = compute_input_filename(env)
    if isfile(fln)
        bv = BVStream(fln)
        m_i = decode(bv, Matrix{Float64})
        m_q = decode(bv, Matrix{Float64})
        print_load_info(env, "Input", fln)
        flush(stdout)
        return true, m_i, m_q
    end
    return false, zeros(2, 2), zeros(2, 2)
end

function save_input(env, m_i, m_q)
    fln = compute_input_filename(env)
    create_dir_from_file(fln)

    bv = BVStream()
    bv |> m_i
    bv |> m_q
    Write(bv, fln)
end

compute_input_filename(env) = env.data_dir * "gen/" * env.input_name * ".bin"

function get_graph_name(env::NEnv, params::AlgParams, K::NNAbsGraph, L::Int = 0, R::Int = 0)
    use_L = (L > 0) ? L : params.L
    use_R = (R > 0) ? R : params.R
    return env.saves_dir *
           env.input_dir *
           K.base_name *
           "/R" *
           string(use_R) *
           "_L" *
           string(use_L) *
           "_a" *
           num2str_u(params.α) *
           ".bin"
end

function comp_graph_name(
    env::NEnv,
    params::AlgParams,
    K::NNAbsGraph,
    L::Int = 0,
    R::Int = 0,
)
    K.filename = get_graph_name(env, params, K, L, R)
end

function comp_graph_perm_name(env, params::AlgParams, baseD::String)
    return env.saves_dir *
           env.input_dir *
           baseD *
           "/PR_R" *
           string(params.R) *
           "_L" *
           string(params.L) *
           "_a" *
           num2str_u(params.α) *
           ".bin"
end

function comp_ground_truth_name(env, f_same::Bool = false)
    baseD = f_same ? "self_true_nn.bin" : "true_nn.bin"
    return env.saves_dir * env.input_dir * baseD
end

function print_load_info(env, base_name, fln)
    @printf("%-20s <== %s\n", base_name, fln)
    flush(stdout)
end

end
