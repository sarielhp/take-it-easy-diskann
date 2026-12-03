using LinearAlgebra
using Printf

BLAS.set_num_threads(1)

function read_fbin(path::String)
    open(path, "r") do io
        n = Int(read(io, Int32))
        d = Int(read(io, Int32))
        mat = Matrix{Float32}(undef, d, n)
        read!(io, mat)
        return mat
    end
end

@inline function exact_sq_l2(q::AbstractVector{Float32}, b::AbstractVector{Float32})
    s = 0.0f0
    @inbounds @simd for j in eachindex(q, b)
        diff = q[j] - b[j]
        s += diff * diff
    end
    return s
end

function verify_first_10(B::Matrix{Float32}, Q::Matrix{Float32}, ids::Matrix{Int32}, dists::Matrix{Float32}, k::Int)
    n = size(B, 2)
    for qi in 1:min(10, size(Q, 2))
        q = @view Q[:, qi]
        all_d = Vector{Tuple{Float32, Int32}}(undef, n)
        @inbounds for bi in 1:n
            all_d[bi] = (exact_sq_l2(q, @view B[:, bi]), Int32(bi - 1))
        end
        sort!(all_d, by = x -> (x[1], x[2]))
        gt100_ids = Set(x[2] for x in all_d[1:k])
        got100_ids = Set(ids[1:k, qi])
        @assert gt100_ids == got100_ids "Query $qi top-$k ID set mismatch"
        gt10_ids = Set(x[2] for x in all_d[1:10])
        got10_ids = Set(ids[1:10, qi])
        @assert gt10_ids == got10_ids "Query $qi top-10 ID set mismatch"
        for r in 1:k
            ref_d = all_d[r][1]
            got_d = dists[r, qi]
            rel = abs(ref_d - got_d) / max(1.0f-12, abs(ref_d))
            @assert rel < 1.0f-4 "Query $qi rank $r dist mismatch: ref=$ref_d got=$got_d"
        end
    end
    println("  Verified 100% exact match on first 10 queries (top-10, top-$k IDs and distances).")
end

function compute_and_save_gt(base_path::String, query_path::String, out_path::String; k::Int = 100, cand_pool::Int = 200)
    t0 = time()
    println("Computing GT: base=$base_path query=$query_path -> $out_path")
    B = read_fbin(base_path)
    Q = read_fbin(query_path)
    d, n = size(B)
    dq, nq = size(Q)
    @assert d == dq "Dimension mismatch: base $d vs query $dq"
    println("  Loaded B=($d, $n), Q=($dq, $nq) in $(round(time() - t0; digits=2))s")

    b_norms = vec(sum(abs2, B; dims=1))
    q_norms = vec(sum(abs2, Q; dims=1))

    q_blk_sz = 500
    b_blk_sz = 100_000

    pool_ids = Matrix{Int32}(undef, cand_pool, nq)
    pool_d2 = fill(Inf32, cand_pool, nq)

    t_sgemm = time()
    for q_lo in 1:q_blk_sz:nq
        q_hi = min(nq, q_lo + q_blk_sz - 1)
        m_q = q_hi - q_lo + 1
        Q_blk = @view Q[:, q_lo:q_hi]
        qn_blk = @view q_norms[q_lo:q_hi]

        # Maintain running top cand_pool for this query block
        cur_pairs = [Vector{Tuple{Float32, Int32}}() for _ in 1:m_q]
        for j in 1:m_q
            sizehint!(cur_pairs[j], 2 * cand_pool)
        end

        for b_lo in 1:b_blk_sz:n
            b_hi = min(n, b_lo + b_blk_sz - 1)
            B_blk = @view B[:, b_lo:b_hi]
            bn_blk = @view b_norms[b_lo:b_hi]

            # Squared L2 via SGEMM: qn .+ bn' .- 2 * (Q_blk' * B_blk)
            D2 = Q_blk' * B_blk
            @inbounds for bj in axes(D2, 2), qi in axes(D2, 1)
                D2[qi, bj] = qn_blk[qi] + bn_blk[bj] - 2.0f0 * D2[qi, bj]
            end

            for qi in 1:m_q
                row = @view D2[qi, :]
                blk_k = min(cand_pool, length(row))
                idx = partialsortperm(row, 1:blk_k)
                vec_p = cur_pairs[qi]
                for p in idx
                    push!(vec_p, (row[p], Int32(b_lo + p - 2)))
                end
                if length(vec_p) > cand_pool
                    partialsort!(vec_p, 1:cand_pool; by = x -> (x[1], x[2]))
                    resize!(vec_p, cand_pool)
                end
            end
        end

        for qi in 1:m_q
            gqi = q_lo + qi - 1
            vec_p = cur_pairs[qi]
            for r in 1:cand_pool
                pool_d2[r, gqi] = vec_p[r][1]
                pool_ids[r, gqi] = vec_p[r][2]
            end
        end
        @printf("  Processed queries %d..%d (%.1fs)\n", q_lo, q_hi, time() - t_sgemm)
        flush(stdout)
    end

    # Exact Float32 squared L2 reranking on top-200 candidates per query
    out_ids = Matrix{Int32}(undef, k, nq)
    out_dists = Matrix{Float32}(undef, k, nq)
    exact_buf = Vector{Tuple{Float32, Int32}}(undef, cand_pool)
    for qi in 1:nq
        q = @view Q[:, qi]
        for r in 1:cand_pool
            id0 = pool_ids[r, qi]
            d2 = exact_sq_l2(q, @view B[:, Int(id0) + 1])
            exact_buf[r] = (d2, id0)
        end
        sort!(exact_buf, by = x -> (x[1], x[2]))
        for r in 1:k
            out_dists[r, qi] = exact_buf[r][1]
            out_ids[r, qi] = exact_buf[r][2]
        end
    end

    verify_first_10(B, Q, out_ids, out_dists, k)

    open(out_path, "w") do io
        write(io, Int32(nq))
        write(io, Int32(k))
        write(io, out_ids)
        write(io, out_dists)
    end
    println("  Wrote $out_path ($(filesize(out_path)) bytes) in $(round(time() - t0; digits=2))s")
end

compute_and_save_gt(
    "/tmp/sariel/disk_ann/data/sift/base.1M.fbin",
    "/tmp/sariel/disk_ann/data/sift/query.10K.fbin",
    "/tmp/sariel/disk_ann/data/sift/gt.1M.ibin",
)

compute_and_save_gt(
    "/tmp/sariel/disk_ann/data/deep1b/base.10M.fbin",
    "/tmp/sariel/disk_ann/data/deep1b/query.public.10K.fbin",
    "/tmp/sariel/disk_ann/data/deep1b/gt.1M.ibin",
)
