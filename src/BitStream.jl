module BitStream

using Graphs

mutable struct BVStream
    bits::BitVector
    pos::Int64
end

function BVStream(bits::BitVector)
    return BVStream(bits, 1)
end

function BVStream()
    return BVStream(BitVector(), 1)
end



function write_k_bits!(bits::BitVector, i::UInt64, k::Integer)
    @assert(0 < k <= 64)
    mx = (k < 64) ? ((UInt64(1) << k) - UInt64(1)) : typemax(UInt64)
    @assert(i <= mx)

    ebits = Vector{Bool}(undef, k)
    for j = 1:k
        ebits[j] = ((i & UInt64(1)) == UInt64(1))
        i = i >> 1
    end

    # Append the bits to the BitVector (LSB-to-MSB order)
    append!(bits, ebits)

    return bits
end

"""
    read_k_bits(bits::BitVector, index::Integer, k::Integer)::UInt64

Reads `k` bits starting from `index` in `bits` (stored in LSB-first order) and
converts them into a `UInt64`.
"""
function read_k_bits(bits::BitVector, index::Integer, k::Integer)::UInt64
    @assert(0 < k <= 64)
    @assert((index >= 1) && ((index + k - 1) <= length(bits)))

    result = zero(UInt64)
    for j = 0:(k-1)
        if bits[index]
            result |= (UInt64(1) << j)
        end
        index += 1
    end

    return result
end

# Return the number of bits needed to store a number between 0 and n
function bits_needed(n::Int)
    @assert(n > 0)
    return round(Int, ceil(log2(n+1)))
end


function digraph_to_bitvec(G::DiGraph, bits::BitVector)
    n::Int = nv(G)
    m::Int = ne(G) # For verification purposes

    k = bits_needed(n)
    #n_bits = k * (m + n) + (sizeof( Int ) * 8) * 3   
    #sizehint!( bits, n_bits )

    #println( "A" )
    write_k_bits!(bits, UInt64(n), sizeof(Int64) * 8)
    write_k_bits!(bits, UInt64(m), sizeof(Int64) * 8)
    write_k_bits!(bits, UInt64(k), sizeof(Int64) * 8)

    for i ∈ 1:n
        N = outneighbors(G, i)
        for v ∈ N
            write_k_bits!(bits, UInt64(v), k)
        end
        write_k_bits!(bits, UInt64(0), k)
    end

    return bits
end

function array_to_bitvec(vec::Vector{Int64}, bits::BitVector)
    n::Int = length(vec)
    k = bits_needed(maximum(vec))
    #println( "n: ", n )
    #println( "K: ", k )
    @assert(k > 0)

    write_k_bits!(bits, UInt64(n), sizeof(Int) * 8)
    write_k_bits!(bits, UInt64(k), sizeof(Int) * 8)

    for v ∈ vec
        write_k_bits!(bits, UInt64(v), k)
    end

    return bits
end

BITS_IN_BYTE = 8
BITS_IN_UInt64 = 64

function array_to_bitvec(vc::Vector{Float64}, out::BitVector)
    n::Int = length(vc)
    bytes = reinterpret(UInt8, vc)

    write_k_bits!(out, UInt64(n), sizeof(Int64) * 8)
    for b ∈ bytes
        write_k_bits!(out, UInt64(b), BITS_IN_BYTE)
    end
end

function matrix_to_bitvec(m::Matrix{T}, out::BitVector) where {T}
    rows, cols = size(m, 1), size(m, 2)

    bytes = reinterpret(UInt8, vec(m))

    write_k_bits!(out, UInt64(rows), sizeof(Int64) * 8)
    write_k_bits!(out, UInt64(cols), sizeof(Int64) * 8)
    for b ∈ bytes
        write_k_bits!(out, UInt64(b), BITS_IN_BYTE)
    end
end


function bitvecDecodeDiGraph(bits::BitVector, pos::Int64 = 1)
    int_size = sizeof(Int64) * 8

    #println( "int_sizeof: ", int_size )
    n = read_k_bits(bits, pos, int_size)
    pos += int_size;
    m = read_k_bits(bits, pos, int_size)
    pos += int_size;
    k = read_k_bits(bits, pos, int_size)
    #println( "KKKKKKKKKKKKKKKK: ", k )
    pos += int_size;

    G = DiGraph{Int64}(n)

    edges::Int = 0
    for i ∈ 1:n
        while true
            dst = read_k_bits(bits, pos, k)
            pos += k
            if dst == 0
                break
            end
            edges += 1
            add_edge!(G, i, dst)
        end
    end

    @assert(m == edges)

    return G, pos
end


function bitvecDecodeArrayInt64(bits::BitVector, pos::Int = 1)
    int_size = sizeof(Int64) * 8

    n = read_k_bits(bits, pos, int_size)
    pos += int_size;
    k = read_k_bits(bits, pos, int_size)
    pos += int_size;

    #println( "rK: ", k )
    #println( "rn: ", n )
    V = Vector{Int64}();
    for i ∈ 1:n
        dst = read_k_bits(bits, pos, k)
        pos += k
        push!(V, dst)
    end

    return V, pos
end

function bitvecDecodeArrayFloat64(bits::BitVector, pos::Int = 1)
    uint_size = sizeof(UInt64) * 8
    float_size = sizeof(Float64) * 8

    @assert(uint_size == float_size)

    n = read_k_bits(bits, pos, uint_size)
    pos += uint_size
    V = Vector{Float64}()

    for i ∈ 1:n
        dst = read_k_bits(bits, pos, float_size)
        pos += float_size

        f = reinterpret(Float64, dst)
        push!(V, f)
    end

    return V, pos
end


function bitvecDecodeMatrixFloat64(bits::BitVector, pos::Int = 1)
    uint_size = sizeof(UInt64) * 8
    float_size = sizeof(Float64) * 8
    @assert(uint_size == float_size)

    rows = read_k_bits(bits, pos, uint_size)
    pos += uint_size;

    cols = read_k_bits(bits, pos, uint_size)
    pos += uint_size;

    m = Matrix{Float64}(undef, rows, cols)

    for c ∈ 1:cols
        for r ∈ 1:rows
            dst = read_k_bits(bits, pos, float_size)
            pos += float_size

            f = reinterpret(Float64, dst)
            m[r, c] = f
        end
    end

    return m, pos
end


function bitvecDecodeMatrixInt64(bits::BitVector, pos::Int = 1)
    uint_size = sizeof(UInt64) * 8
    float_size = sizeof(Float64) * 8
    @assert(uint_size == float_size)

    rows = read_k_bits(bits, pos, uint_size)
    pos += uint_size;

    cols = read_k_bits(bits, pos, uint_size)
    pos += uint_size;

    m = Matrix{Int64}(undef, rows, cols)

    for c ∈ 1:cols
        for r ∈ 1:rows
            dst = read_k_bits(bits, pos, float_size)
            pos += float_size

            m[r, c] = dst
        end
    end

    return m, pos
end


function uint8_vec_bitvec(bv::Vector{UInt8})
    out = BitVector()

    for byte ∈ bv
        for i ∈ 0:7
            push!(out, (byte & (1 << i)) != 0)
        end
    end
    return out
end

#####################################################################################

function (Base.:|>)(out::BVStream, val::UInt64)
    write_k_bits!(out.bits, UInt64(val), sizeof(UInt64) * 8)
    # The push! function modifies the array in place and returns the modified array.
    return out
end

function (Base.:|>)(out::BVStream, G::DiGraph)
    digraph_to_bitvec(G, out.bits)
    return out
end

function (Base.:|>)(out::BVStream, vec::Vector{Int64})
    array_to_bitvec(vec, out.bits)
    return out
end

function (Base.:|>)(out::BVStream, vec::Vector{Float64})
    array_to_bitvec(vec, out.bits)
    return out
end

function (Base.:|>)(out::BVStream, m::Matrix{Float64})
    matrix_to_bitvec(m, out.bits)
    return out
end

function (Base.:|>)(out::BVStream, m::Matrix{Int64})
    matrix_to_bitvec(m, out.bits)
    return out
end

function (Base.:|>)(out::BVStream, i::Int64)
    write_k_bits!(out.bits, UInt64(i), BITS_IN_UInt64)
    return out
end


function decode(bv::BVStream, T::Type{<:Int64})
    n = read_k_bits(bv.bits, bv.pos, BITS_IN_UInt64)
    bv.pos += BITS_IN_UInt64
    return Int64(n)
end

function decode(bv::BVStream, T::Type{<:DiGraph{Int64}})
    G, bv.pos = bitvecDecodeDiGraph(bv.bits, bv.pos)
    return G
end

function decode(bv::BVStream, T::Type{<:Vector{Int64}})
    #println( "Decoding array of int!" )
    V, bv.pos = bitvecDecodeArrayInt64(bv.bits, bv.pos)
    return V
end

function decode(bv::BVStream, T::Type{<:Vector{Float64}})
    V, bv.pos = bitvecDecodeArrayFloat64(bv.bits, bv.pos)
    return V
end


function decode(bv::BVStream, T::Type{Matrix{Float64}})
    m, bv.pos = bitvecDecodeMatrixFloat64(bv.bits, bv.pos)
    return m
end

function decode(bv::BVStream, T::Type{Matrix{Int64}})
    m, bv.pos = bitvecDecodeMatrixInt64(bv.bits, bv.pos)
    return m
end


function Write(bv::BVStream, filename::String)
    @assert(typeof(bv.bits) == BitVector)
    w = write(filename, bv.bits)
    @assert(w > 0)
end

function BVStream(filename::String)
    u_2 = read(filename)
    bits = uint8_vec_bitvec(u_2)

    return BVStream(bits, 1)
end


export BVStream
export decode
export Write

end
