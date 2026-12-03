#! /bin/env julial

push!(LOAD_PATH, pwd()*"/src/")
push!(LOAD_PATH, pwd()*"/main/")

#using   Graphs
#using   Distances
#using   DataStructures
using Printf, Format
using Random
#using   Accessors
#using   Utils
#using   JSON3
using Dates
using DataFrames, CSV
using Plots

function print_column_names(df::DataFrame)
    # Get the names as an array of strings
    cols = names(df)

    println("Data-Frame Column Names:")
    for col in cols
        println("- ", col)
    end
end


function print_unique_column_values(df::DataFrame, col_name::Union{Symbol,String})
    # check if the column exists to avoid a crash
    if !hasproperty(df, Symbol(col_name))
        error("Column '$col_name' does not exist in the DataFrame.")
    end

    # Extract the column and get unique values
    u = unique(df[!, col_name])

    println("----- Field name: ", col_name)
    sort!(u)
    for x ∈ u
        println(x)
    end
end

function filter_by_substring(df::DataFrame, column::Symbol, substring::String)
    # Use the subset function with a lazy reference to the column
    return subset(
        df,
        column => ByRow(val -> occursin(lowercase(substring), lowercase(string(val)))),
    )
end


function filter_by_exact_value(df::DataFrame, column::Symbol, target_value)
    return subset(df, column => ByRow(==(target_value)))
end

function df_select_exact(df::DataFrame, n::Int, str::String)
    df_a = filter_by_exact_value(df, :n_input, n)
    df_b = filter_by_exact_value(df_a, :NAME, str)
    sort!(df_b, [:Width, :NAME])
    return df_b
end

function df_select(df, n, str)
    df_a = filter_by_exact_value(df, :n_input, n)
    df_b = filter_by_substring(df_a, :NAME, str)
    sort!(df_b, [:Width, :NAME])
    return df_b
end

function general_dump(df)
    print_column_names(df)

    print_unique_column_values(df, :Input)
    print_unique_column_values(df, :NAME)
    print_unique_column_values(df, :Width)
end

function clean_string(input_str::String)
    # 1. Replace _ with , only when between two digits
    # \d represents a digit, and \1, \2 refer to the captured groups
    step1 = replace(input_str, r"(\d)_(\d)" => s"\1,\2")

    # 2. Replace all remaining underscores with a space
    result = replace(step1, "_" => " ")

    return result
end


function main_args_old(args)
    filename_results = "results/experiment.csv"
    df = CSV.read(filename_results, DataFrame)

    general_dump(df)

    is_float = eltype(df.AvgCost) <: AbstractFloat
    println("is_float: ", is_float)

    df_a = filter_by_exact_value(df, :n_input, 1_000_000)

    df_b = filter_by_substring(df_a, :NAME, "08_DAPurec2")
    #df_c_dann = filter_by_substring( df_a, :NAME, "04_da_rnd_init_daR_")
    #df_c = filter_exact_value( df_a, :NAME, "grd_naive_0_8")
    #df_b_pure = filter_by_substring( df_a, :NAME, "08_DAPure_2_4c2")

    #df_out = vcat(df_b, df_b_pure, df_c_dann)    
    #df_out = vcat(df_b, df_c_dann)    
    df_out = df_b
    sort!(df_out, [:Width, :NAME])

    input_str = clean_string(String(df_out.Input[1]))
    #    println( "Name: ", df_out.NAME[1] )


    p = plot(
        df_out.Width,
        df_out.SuccRate,
        label = input_str,
        linewidth = 2,
        marker = :circle,      # Adds dots at the vertices
        title = "Width of search vs. navigability",
        xlabel = "Width",
        ylabel = "Success reate",
        xticks = 1:2:11,
    )

    # 3. Save to PDF
    mkpath("results/figs/")
    savefig(p, "results/figs/my_plot.pdf")



    #println( "Starting window..." )
    #=
    table_format = TextTableFormat(borders = text_table_borders__unicode_rounded);
    pretty_table( df_out,
                  table_format =table_format
                  #borders = text_table_borders__unicode_rounded
                  #backend = PrettyTables.tf_unicode_rounded
                  )
    =#
    #println( df_out )
    CSV.write("results/out.csv", df_out)

    return 0
end

function main_empty()
    main_args_old(String[])
end


function is_ijulia()
    return isdefined(Main, :IJulia) #&& Main.IJulia.in_ipython )
end

function is_repl()
    if is_ijulia()
        return false
    end
    return isinteractive();
end

function is_script()
    if is_ijulia() || is_repl()
        return false
    end
    return !isempty(PROGRAM_FILE)
end

function detect_environment()
    if isdefined(Main, :IJulia)
        println("🚀 Situation: Running in IJulia (Jupyter Notebook/Lab)")
    elseif isinteractive()
        println("💻 Situation: Running in the REPL (Interactive Terminal)")
    elseif !isempty(PROGRAM_FILE)
        println("📜 Situation: Running as a Script (e.g., julia script.jl)")
    else
        println("❓ Situation: Unknown environment")
    end
end


"""
    save_plot_metadata(pdf_path, details, file, line)

Writes metadata and caller source info to a .txt file.
"""
function save_plot_metadata(pdf_path::String, details::String, file::String, line::Int)
    base_name, _ = splitext(pdf_path)
    txt_path = base_name * ".txt"

    open(txt_path, "w") do io
        println(io, "Date: ", Dates.today())
        println(io, "Time: ", Dates.format(now(), "HH:MM:SS"))
        println(io, "Source: ", file, " (Line ", line, ")")
        println(io, "-"^40)
        println(io, details)
    end
    println("Metadata saved: $txt_path")
end

function mat_add_row(mat, vec)
    # Check if the matrix is empty (size 0x0 or 0 columns)
    if isempty(mat)
        # Reshape the vector into a 1-row Matrix
        return reshape(vec, 1, :)
    else
        # Vertically concatenate the matrix and the row-ified vector
        return [mat; vec']
    end
end

function main_fake(args)
    #println( "main(args) started")
    if is_ijulia()
        println("IJulia environment. Bailing out. (Not that it matters.)")
        #        exit( 0 );
        return
    end
    detect_environment()
    if is_repl()
        println("Runing in the repl!")
    end
    println("Default (@main) was run")

    return main_args_old(args)
end
