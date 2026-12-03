#! /bin/env julial

using CSV
using DataFrames
using Plots
using Dates
#using Plots
#using TableView
#using Plots

include(pwd() * "/main/plot_results.jl")


macro log_metadata(pdf_path, details)
    return :(save_plot_metadata(
        $(esc(pdf_path)),
        $(esc(details)),
        $(string(__source__.file)),
        $(__source__.line),
    ))
end

function read_input()
    filename_results = "results/experiment.csv"
    println("Reading: ", filename_results);
    flush(stdout)
    df_full = CSV.read(filename_results, DataFrame)
    println("... done \n");
    flush(stdout)

    mkpath("info/")

    info_fl_name = "info/output.txt"
    fl_info = open(info_fl_name, "w")

    println(fl_info, "Column names:")

    for name ∈ names(df_full)
        println(fl_info, name)
    end
    flush(fl_info)
    println(fl_info, "-"^50)

    println(fl_info, "\ninput sizes: ", unique(sort(df_full.n_input))')
    println(fl_info, "\nInput : ", unique(sort(df_full.Input))')
    println(fl_info, "\nNames  : ")
    snames = unique(sort(df_full.NAME))
    for name ∈ snames
        println(fl_info, name)
    end
    flush(fl_info)
    println("Info: ", info_fl_name)

    df_dann = filter_by_substring(df_full, :Input, "sift")
    #    println( "Number of rows: ", nrow( df_dann ) )
    @assert(nrow(df_dann) > 0)
    W = unique(sort(df_dann.Width))
    println(fl_info, "\nWidths     : ", W')
    flush(fl_info)

    return df_dann, fl_info
end

function add_plot_e!(dfx, p, W, size, str, input_str = "")
    println("|W|: ", length(W))
    WC = [i for i = 1:length(W)]
    d_a = filter_by_substring(dfx, :n_input, string(size))
    d_b = filter_by_exact_value(d_a, :NAME, str)
    vx = d_b.SuccRate;
    if (length(vx) != length(W))
        println("vx: ", vx)
        println("W : ", W)
        println(d_b);
        println(d_a);
        @assert(length(vx) == length(W))
    end

    if input_str == ""
        input_str = uppercase(clean_string(String(d_b.Input[1])))
    end
    Plots.plot!(
        p,
        WC,
        d_b.SuccRate,
        marker = :circle,
        label = input_str,
        linewidth = 2,
        ygrid = false, #yaxis=false
    )
end

function add_plot!(dfx, p, W, size)
    add_plot_e!(dfx, p, W, size, "08_DAPure_c2")
end

function plot_details(str)
    p_info = Plots.plot(
        annotate = (0.5, 0.5, Plots.text(str, 12)),
        framestyle = :none,
        ticks = false,
    )
    return p_info
end


function plot_navigability(df_out)
    W = unique(sort(df_out.Width))

    input_str = clean_string(String(df_out.Input[1]))

    p = Plots.plot(
        titlefontsize = 8,    # Sets the title size
        xlabel = "Width",
        ylabel = "Navigability: Success rate %",
        linewidth = 2,
        xticks = (eachindex(W), W),
        grid = true,
        gridcolor = :lightblue,
        gridlinewidth = 1.5,
        gridalpha = 0.9,
        ygrid = false,
    )



    pdf_file = "results/figs/dann_navigability.pdf"

    add_plot!(df_out, p, W, 1_600)
    add_plot!(df_out, p, W, 102_400)
    add_plot!(df_out, p, W, 1_000_000)

    savefig(p, pdf_file)
    @log_metadata(
        pdf_file,
        """
Width of search vs. navigability (DiskANN)
    Uses 08_DAPurec2 in code. 
        SIFT data 1,600 / 102,400, 1,000,000.
        """
    )
    println("Saved: ", pdf_file, "\n");
    flush(stdout)
end

function plot_empty_init(df_out)
    W = unique(sort(df_out.Width))
    input_str = clean_string(String(df_out.Input[1]))
    p = Plots.plot(
        title = "DiskAnn: Random init vs. empty init",
        xlabel = "Width",
        ylabel = "Navigability: Success rate %",
        linewidth = 2,
        xticks = (eachindex(W), W),
        grid = true,
        gridcolor = :lightblue,     # Set color to light blue
        gridlinewidth = 1.5,        # Make lines narrow
        gridalpha = 0.9,            # Optional: make them slightly transparent for a "softer" look
        ygrid = false,
    )
    add_plot_e!(df_out, p, W, 1_000_000, "02_da_empty_daE_α2_c2", "Empty init c2")
    add_plot_e!(df_out, p, W, 1_000_000, "02_da_empty_daE_α2_c3", "Empty init c3")
    add_plot_e!(df_out, p, W, 1_000_000, "08_DAPure_c2", "Random graph init (c2)")

    pdf_file = "results/figs/dann_random_vs_empty_init.pdf"
    savefig(p, pdf_file)
    @log_metadata(
        pdf_file,
        """
Random init vs. empty init.
    Uses 08_DAPure_c2 in code vs. "02_da_empty_daE_α2_c0,1,4,5
        SIFT data 1,000,000.
        """
    )
    println("Saved: ", pdf_file, "\n");
    flush(stdout)
end

function print_values(d_a, col)
    println(col, " : ", unique(sort(d_a[!, col])))
    flush(stdout)
end

function extract_succ_rate(df, size, str, clean)
    mat = Float64[;;]
    for i = 0:clean
        nstr = str * "_c" * string(i)
        d_a = filter_by_exact_value(df, :NAME, nstr)
        print_values(d_a, :n_input)
        d_b = filter_by_exact_value(d_a, :n_input, size)
        #        println( d_b )
        #       exit( -1 )
        #        println( d_a)
        println(d_a.SuccRate)
        mat = mat_add_row(mat, d_a.SuccRate)
        #return  mat;
    end
    return mat
end


function plot_cleaning_benefit(df_out)
    W = unique(sort(df_out.Width))

    m = extract_succ_rate(df_out, 1_000_000, "08_DAPure", 10)

    input_str = clean_string(String(df_out.Input[1]))
    p = Plots.plot(
        title = "DiskAnn The benefit of cleaning",
        xlabel = "Width",
        ylabel = "Navigability: Success rate %",
        linewidth = 2,
        xticks = (eachindex(W), W),
        grid = true,                # Ensure the grid is on
        gridcolor = :lightblue,     # Set color to light blue
        gridlinewidth = 1.5,        # Make lines narrow
        gridalpha = 0.9,            # Optional: make them slightly transparent for
    )
    add_plot_e!(df_out, p, W, 1_000_000, "08_DAPure_c0", "C0")
    add_plot_e!(df_out, p, W, 1_000_000, "08_DAPure_c1", "C1")
    add_plot_e!(df_out, p, W, 1_000_000, "08_DAPure_c2", "C2")
    add_plot_e!(df_out, p, W, 1_000_000, "08_DAPure_c3", "C3")
    add_plot_e!(df_out, p, W, 1_000_000, "08_DAPure_c4", "C4")
    add_plot_e!(df_out, p, W, 1_000_000, "08_DAPure_c5", "C5")
    add_plot_e!(df_out, p, W, 1_000_000, "08_DAPure_c6", "C6")
    add_plot_e!(df_out, p, W, 1_000_000, "08_DAPure_c7", "C7")
    add_plot_e!(df_out, p, W, 1_000_000, "08_DAPure_c8", "C8")
    add_plot_e!(df_out, p, W, 1_000_000, "08_DAPure_c9", "C9")
    add_plot_e!(df_out, p, W, 1_000_000, "08_DAPure_c10", "C10")


    pdf_file = "results/figs/dann_cleaning.pdf";

    savefig(p, pdf_file)
    println("Saved: ", pdf_file);
    flush(stdout)
    @log_metadata(
        pdf_file,
        """
The enefit of cleaning. The first two iterations are quite useful,
but after that the benefit becomes quite marginal. This is with DiskAnn.
SIFT data 1,000,000.
"""
    )

    ##########################################################
    rows = size(m, 1) - 2
    R = ["c"*string(i + 1) for i ∈ 1:rows]
    RC = [i for i ∈ 1:rows]

    q = Plots.plot(
        title = "DiskAnn The relative benefit of cleaning",
        xlabel = "Clearning iteration",
        ylabel = "(ci Performance) / (c2 performance)",
        linewidth = 2,
        xticks = (eachindex(R), R),
        grid = true,                # Ensure the grid is on
        gridcolor = :lightblue,     # Set color to light blue
        gridlinewidth = 1.5,        # Make lines narrow
        gridalpha = 0.9,
        ygrid = false,
        legend = :outerright,
    )

    for i ∈ eachindex(W)
        C = m[:, i]
        ℓ = length(C)
        O = Float64[]
        push!(O, 1.0)
        for j ∈ 4:ℓ
            push!(O, C[j] / C[3])
        end

        Plots.plot!(
            q,
            RC,
            O,
            marker = :circle,
            label = "w"*string(W[i]),
            linewidth = 2,
            ygrid = false, #yaxis=false
        )
    end
    pdf_file = "results/figs/cleaning_benefit.pdf";

    savefig(q, pdf_file)
    println("Saved: ", pdf_file);
    flush(stdout)

end

function run_all()
    println("run all start");
    flush(stdout)
    cd(joinpath(@__DIR__, ".."))
    pwd()
    detect_environment()

    df_dann, fl_info = read_input()

    mkpath("results/figs/")

    df_out = df_dann

    plot_navigability(df_dann)
    plot_empty_init(df_dann)
    plot_cleaning_benefit(df_dann)
end

#! /bin/env julia

function (@main)(args)
    println("Hello world!");
    run_all()

    return 0
end
