# High-level graph builder functions

function greedy_permutation(env, m_i, n, m_q)
    f_load, I, D = load_permutation(env, "greedy")
    if f_load
        return I, D
    end

    PS = MPointsSpace(m_i, n)
    printlnf("Computing greedy permutation..")
    @timeit env.T "Greedy Permutation" I, D, _ = greedy_permutation_naive(PS, n)


    printlnf("SAVED permutation: ")
    save_permutation(env, "greedy", I, D)

    return I, D
end
