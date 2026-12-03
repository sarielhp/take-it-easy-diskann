############################################################################

module Utils

export num2str_u
export create_dir_from_file
export bstring

export add_edges!
export set_out_edges!

export read_fvecs, read_fbin, read_fbin_n, read_ibin, write_fbin, write_ibin
export delete_fast!

export printlnf, is_power_of_two, is_power_of_four

export generate_directed_random_graph
export generate_directed_binary_tree

export random_perm_no_selfies

#####################################################

using Printf
using Graphs
using Mmap
using Format, Random

function mmap_read_fbin(filename::String)
    nvecs, dim = open(filename, "r") do f
        (read(f, Int32), read(f, Int32))
    end
    return Mmap.mmap(filename, Matrix{Float32}, (dim, nvecs), 8)
end

function read_fbin(
    filename::String,
    start_idx::Int = 0,
    chunk_size::Union{Int,Nothing} = nothing,
)
    m = open(filename, "r") do f
        nvecs = read(f, Int32)
        dim = read(f, Int32)

        seek(f, 8 + start_idx * sizeof(Float32) * dim)

        nvecs_to_read = isnothing(chunk_size) ? nvecs - start_idx : chunk_size

        arr = Vector{Float32}(undef, nvecs_to_read * dim)
        readbytes!(f, reinterpret(UInt8, arr))

        reshape(arr, (dim, nvecs_to_read))
    end

    println("Rows : ", size(m, 1))
    println("Cols : ", size(m, 2))

    return m
end

function read_fbin_n(filename::String, n::Int = 0)
    return open(filename, "r") do f
        nvecs = read(f, Int32)
        dim = read(f, Int32)

        if n != 0
            nvecs = min(nvecs, n)
        end
        seek(f, 8)

        arr = Vector{Float32}(undef, nvecs * dim)
        readbytes!(f, reinterpret(UInt8, arr))

        reshape(arr, (dim, nvecs))
    end
end

function read_ibin(
    filename::String,
    start_idx::Int = 0,
    chunk_size::Union{Int,Nothing} = nothing,
)
    return open(filename, "r") do f
        nvecs = read(f, Int32)
        dim = read(f, Int32)

        seek(f, 8 + start_idx * sizeof(Int32) * dim)

        nvecs_to_read = isnothing(chunk_size) ? nvecs - start_idx : chunk_size

        arr = Vector{Int32}(undef, nvecs_to_read * dim)
        readbytes!(f, reinterpret(UInt8, arr))

        reshape(arr, (dim, nvecs_to_read))'
    end
end

function write_fbin(filename::String, vecs::Matrix{Float32})
    open(filename, "w") do f
        nvecs, dim = size(vecs)

        write(f, Int32(nvecs))
        write(f, Int32(dim))
        write(f, vecs')
    end
end

function write_ibin(filename::String, vecs::Matrix{Int32})
    open(filename, "w") do f
        nvecs, dim = size(vecs)

        write(f, Int32(nvecs))
        write(f, Int32(dim))
        write(f, vecs')
    end
end

"""
    read_fvecs(filename::String, n::Int = 0)

Reads a binary `.fvecs` file and returns a matrix where each column is a vector.
"""
function read_fvecs(filename::String, n::Int = 0)
    return open(filename, "r") do io
        if eof(io)
            throw(ErrorException("File is empty or malformed: $filename"))
        end
        d = read(io, Int32)

        if d <= 0
            throw(ErrorException("Invalid vector dimension read from file: d = $d."))
        end

        vec_record_size_bytes = sizeof(Int32) + d * sizeof(Float32)

        seekend(io)
        file_size_bytes = position(io)

        if file_size_bytes % vec_record_size_bytes != 0
            throw(
                ErrorException(
                    "File size is not a multiple of the vector record size, indicating a malformed file.",
                ),
            )
        end

        seekstart(io)

        num_vectors = div(file_size_bytes, vec_record_size_bytes)
        if n > 0
            num_vectors = min(num_vectors, n)
        end

        data = zeros(Float32, d, num_vectors)

        for i = 1:num_vectors
            current_d = read(io, Int32)
            if current_d != d
                throw(
                    ErrorException(
                        "Inconsistent vector dimension detected at vector $i: expected $d, but got $current_d.",
                    ),
                )
            end

            read!(io, view(data, :, i))
        end

        data
    end
end

function delete_fast!(vec::Vector, pos)
    vec[pos] = vec[end]
    pop!(vec)

    return vec
end

function num2str_u(num)
    str = replace(format(num, commas = true), "," => "_")
    return replace(str, "." => "_")
end

function create_dir_from_file(filename)
    dir_path = dirname(filename)
    if !isempty(dir_path)
        mkpath(dir_path)
    end
end

function bstring(b::Bool)::String
    return b ? "T" : "F"
end

function add_edges!(G, list, dst, max_degree::Int = 0)
    if max_degree <= 0
        max_degree = typemax(Int)
    end

    for u ∈ list
        if outdegree(G, u) < max_degree
            add_edge!(G, u, dst)
        end
    end
end

function printlnf(args...)
    println(args...)
    flush(stdout)
end

function is_power_of_two(n::Integer)
    return (n > 0) && ((n & (n - 1)) == 0)
end

function is_power_of_four(n::Integer)
    return is_power_of_two(n) && (trailing_zeros(n) % 2 == 0)
end

function generate_directed_random_graph(n::Int, d::Int)
    G = DiGraph(n)

    for round_idx ∈ 1:d
        if n > 100000
            print("            round: ", round_idx, "/", d, "    \r")
            flush(stdout)
        end
        p = random_perm_no_selfies(n)
        for i ∈ 1:n
            if !has_edge(G, i, p[i])
                add_edge!(G, i, p[i])
            end
        end
    end

    printlnf("")

    return G
end

function generate_directed_binary_tree(n::Int)
    G = DiGraph(n)

    for i ∈ 1:n
        n_l = min(2 * i + 1, n)
        n_r = min(2 * i, n)
        if !has_edge(G, i, n_l)
            add_edge!(G, i, n_l)
        end
        if !has_edge(G, i, n_r)
            add_edge!(G, i, n_r)
        end
    end

    return G
end

function random_perm_no_selfies(n)
    if n <= 1
        return collect(1:n)
    end
    while true
        p = randperm(n)

        f_good = true
        for i ∈ 1:n
            if p[i] == i
                f_good = false
                break
            end
        end
        if f_good
            return p
        end
    end
end

function set_out_edges!(G, p, out)
    neighbors_to_delete = Set{Int}(collect(outneighbors(G, p)))
    del_list = setdiff(neighbors_to_delete, out)
    add_list = setdiff(out, neighbors_to_delete)

    for t in del_list
        rem_edge!(G, p, t)
    end
    for t in add_list
        add_edge!(G, p, t)
    end
end

end
