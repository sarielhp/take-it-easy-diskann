module GraphSearch

using DataStructures
using MetricSpace
using Accessors
using Graphs

struct QEntry
    vertex::Int
    hop_dist::Int
    v_order::Int  # The order in which the point was visited
    prev::Int     # previous vertex in the BFS
    dist::Float64
end

"""
    SearchWorkspace

Reusable O(n)-sized scratch buffers for graph search using O(1) generation-stamp
resets so repeated queries avoid per-query O(n) allocations.
"""
mutable struct SearchWorkspace
    n::Int
    stamp::Int
    visited_gen::Vector{Int}
    queued_gen::Vector{Int}
    eval_gen::Vector{Int}
    prev::Vector{Int}
    vals_f::Vector{Float64}
end

function SearchWorkspace(n::Int)
    return SearchWorkspace(
        n,
        0,
        zeros(Int, n),
        zeros(Int, n),
        zeros(Int, n),
        zeros(Int, n),
        zeros(Float64, n),
    )
end

function reset_workspace!(ws::SearchWorkspace, n::Int)::Int
    if ws.n < n
        ws.n = n
        resize!(ws.visited_gen, n)
        resize!(ws.queued_gen, n)
        resize!(ws.eval_gen, n)
        resize!(ws.prev, n)
        resize!(ws.vals_f, n)
        fill!(ws.visited_gen, 0)
        fill!(ws.queued_gen, 0)
        fill!(ws.eval_gen, 0)
        ws.stamp = 0
    end
    if ws.stamp >= typemax(Int) - 1
        fill!(ws.visited_gen, 0)
        fill!(ws.queued_gen, 0)
        fill!(ws.eval_gen, 0)
        ws.stamp = 0
    end
    ws.stamp += 1
    return ws.stamp
end

function find_k_lowest_f(
    G,
    u::Int,
    L::Int,
    f::Function;
    ws::Union{Nothing,SearchWorkspace} = nothing,
)
    @assert(L > 0)
    n = nv(G)

    cost::Int = 0
    @inline function eval_f(z)
        cost += 1
        return f(z)
    end

    pq = PriorityQueue{Int,Float64}()
    result = PriorityQueue{Int,Float64}(Base.Reverse)

    u_val = eval_f(u)
    enqueue!(pq, u, u_val)
    enqueue!(result, u, u_val)

    visited_list = Int[u]
    if ws !== nothing
        stamp = reset_workspace!(ws, n)
        vgen = ws.visited_gen
        vgen[u] = stamp
    else
        visited_set = Set{Int}([u])
    end

    f_threshold = false
    threshold = -10.0

    while !isempty(pq)
        v, v_val = peek(pq)
        dequeue!(pq)

        if length(result) >= L
            f_threshold = true
            while length(result) > L
                dequeue!(result)
            end
            _, threshold = peek(result)
            if v_val > threshold
                break
            end
        end

        result[v] = v_val

        for o ∈ outneighbors(G, v)
            if ws !== nothing
                if ws.visited_gen[o] == stamp
                    continue
                end
                ws.visited_gen[o] = stamp
            else
                if o ∈ visited_set
                    continue
                end
                push!(visited_set, o)
            end
            push!(visited_list, o)

            o_val = eval_f(o)
            if f_threshold && (threshold < o_val)
                continue
            end

            enqueue!(pq, o, o_val)
            enqueue!(result, o, o_val)
        end
    end

    cl = collect(result)
    rs = [(cl[i][1], Float64(cl[i][2])) for i ∈ length(cl):-1:1]

    return rs, cost, Set(visited_list)
end

function extract_path(v::Int, start_u::Int, get_val, get_prev, path)
    while v > 0
        push!(path, (v, get_val(v)))
        if v == start_u
            break
        end
        v = get_prev(v)
    end
    return path
end

"""
    find_k_lowest_f_greedy(G, u::Int, k::Int, f; ...)

Finds the `k` vertices in directed graph `G` reachable from `u` with the lowest
values under `f` using greedy best-first beam search.

Returns `(rs, cost, visited, visited_out, path)`.
"""
function find_k_lowest_f_greedy(
    G,
    u::Int,
    k::Int,
    f;
    f_path::Bool = false,
    max_v::Int = typemax(Int),
    top_count::Int = 0,
    f_aggressive::Bool = false,
    edge_func = (args...) -> nothing,
    ws::Union{Nothing,SearchWorkspace} = nothing,
)
    @assert(k > 0)
    n = nv(G)

    pq = PriorityQueue{Int,QEntry}(Base.Order.By(p -> p.dist))
    result = PriorityQueue{Int,QEntry}(Base.Order.By(p -> -p.dist))

    visited_out = Vector{QEntry}()
    visited_list = Int[]
    cost::Int = 0
    f_threshold = false
    threshold = -10.0

    if ws !== nothing
        stamp = reset_workspace!(ws, n)
        vgen = ws.visited_gen
        qgen = ws.queued_gen
        egen = ws.eval_gen
        prev_arr = ws.prev
        vals_arr = ws.vals_f
        prev_arr[u] = 0
    else
        visited_set = Set{Int}()
        queued_set = Set{Int}()
        prev_dict = Dict{Int,Int}()
        vals_dict = Dict{Int,Float64}()
    end

    @inline function eval_f(y::Int)
        if ws !== nothing
            if egen[y] == stamp
                return vals_arr[y]
            end
            cost += 1
            val = f(y)
            egen[y] = stamp
            vals_arr[y] = val
            return val
        else
            if haskey(vals_dict, y)
                return vals_dict[y]
            end
            cost += 1
            val = f(y)
            vals_dict[y] = val
            return val
        end
    end

    @inline function is_seen(y::Int)
        if ws !== nothing
            return (vgen[y] == stamp) || (qgen[y] == stamp)
        else
            return (y ∈ visited_set) || (y ∈ queued_set)
        end
    end

    @inline function ignore_it(y::Int)
        if ws !== nothing
            qgen[y] = stamp
        else
            push!(queued_set, y)
        end
    end

    @inline function queue_it(y::Int, ent::QEntry, prev_y::Int)
        if ws !== nothing
            if qgen[y] == stamp
                return
            end
            prev_arr[y] = prev_y
            qgen[y] = stamp
        else
            if y ∈ queued_set
                return
            end
            prev_dict[y] = prev_y
            push!(queued_set, y)
        end
        enqueue!(pq, y, ent)
        enqueue!(result, y, ent)
    end

    u_val = eval_f(u)
    u_ent = QEntry(u, 1, 1, u, u_val)
    queue_it(u, u_ent, u)

    visit_count = 0
    while !isempty(pq)
        v::Int, v_ent::QEntry = peek(pq)
        v_hop, v_val = v_ent.hop_dist, v_ent.dist
        dequeue!(pq)

        if f_aggressive && f_threshold && (v_val > threshold)
            break
        end

        visit_count += 1
        @reset v_ent.v_order = visit_count
        push!(visited_out, v_ent)
        push!(visited_list, v)

        if ws !== nothing
            vgen[v] = stamp
        else
            push!(visited_set, v)
        end

        if length(result) >= k
            f_threshold = true
            while length(result) > k
                dequeue!(result)
            end
            _, peek_ent = peek(result)
            threshold = peek_ent.dist
            if v_val > threshold
                break
            end
        end

        for o ∈ outneighbors(G, v)
            if o >= max_v || is_seen(o)
                continue
            end

            edge_func(v, o)

            o_val = eval_f(o)
            if f_threshold && (threshold < o_val)
                ignore_it(o)
                continue
            end

            o_ent = QEntry(o, v_hop + 1, -1, v, o_val)
            queue_it(o, o_ent, v)
        end
    end

    cl = collect(result)
    rs::Vector{QEntry} = [cl[i][2] for i ∈ length(cl):-1:1]

    path = Vector{Tuple{Int,Float64}}()
    if f_path && !isempty(rs)
        if ws !== nothing
            extract_path(rs[1].vertex, u, y -> vals_arr[y], y -> prev_arr[y], path)
        else
            extract_path(
                rs[1].vertex,
                u,
                y -> vals_dict[y],
                y -> get(prev_dict, y, 0),
                path,
            )
        end
    end

    if top_count == 0 || top_count <= k
        return rs, cost, Set(visited_list), visited_out, path
    else
        sort!(visited_out, by = j -> j.dist)
        len = min(top_count, length(visited_out))
        return visited_out[1:len], cost, Set(visited_list), visited_out, path
    end
end

export QEntry, SearchWorkspace, reset_workspace!
export find_k_lowest_f, find_k_lowest_f_greedy

end
