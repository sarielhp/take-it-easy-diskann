#! /bin/env julial

using JSON

function unflatten_dict(d::Dict, separator = ".")
    result = Dict{String,Any}()
    for (key, value) in d
        parts = split(string(key), separator)
        current = result
        for i = 1:(length(parts)-1)
            k = parts[i]
            if !haskey(current, k)
                current[k] = Dict{String,Any}()
            end
            current = current[k]
        end
        current[parts[end]] = value
    end
    return result
end

raw = read("results/timing.jsonl", String)
for block in split(strip(raw), r"\n(?=\{)")
    isempty(strip(block)) && continue
    row = JSON.parse(block)
    d_h = unflatten_dict(row)
    println("\n\n")
    println(
        "Date: ",
        get(row, "Date", ""),
        " Host: ",
        get(row, "Host", ""),
        "  Inp: ",
        get(row, "Input", ""),
        "  n: ",
        get(row, "N_items", ""),
        "\n",
    )
    JSON.print(d_h, 2)
    println()
end
